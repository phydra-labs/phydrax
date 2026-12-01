#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import cast, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization.spatial import PreparedSparseVoxelGrid, SparseVoxelField
from ..discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
)
from ..typing import checked
from ._certificate import (
    DistanceSemantics,
    ExactSDFEnclosureCertificate,
    FieldCertificate,
    FieldRegularity,
    level_set_interpolation_certificate,
    SignReliability,
    ZeroSetAccuracy,
)
from ._contracts import CompiledGeometry
from .simplicial._bvh import TriangleBVH


@final
class VoxelGeometrySamplingEvidence(NonTrainableState, StrictModule):
    """Numerical and enclosure evidence for sampled voxel geometry."""

    active_samples: jax.Array
    finite_samples: jax.Array
    certified_sign_samples: jax.Array
    unresolved_samples: jax.Array
    maximum_enclosure_width: jax.Array
    finite: jax.Array
    successful: jax.Array


@final
class PreparedVoxelGeometrySamples(StrictModule):
    """Sampled boundary field with explicit sign-enclosure authority."""

    field: SparseVoxelField
    lower_bounds: jax.Array
    upper_bounds: jax.Array
    sign_certified: jax.Array
    narrow_band: jax.Array
    evidence: VoxelGeometrySamplingEvidence
    certificate: FieldCertificate = eqx.field(static=True)
    sampling_id: str = eqx.field(static=True)


@final
class VoxelGeometrySamplingPlan(StrictModule, NonTrainableState):
    """Sample a compiled boundary field on an existing sparse voxel topology."""

    grid: PreparedSparseVoxelGrid
    enclosure: ExactSDFEnclosureCertificate | None = eqx.field(static=True)
    enclosure_geometry: CompiledGeometry | None
    narrow_band_width: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        grid: PreparedSparseVoxelGrid,
        /,
        *,
        enclosure: ExactSDFEnclosureCertificate | None = None,
        enclosure_geometry: CompiledGeometry | None = None,
        narrow_band_width: float | None = None,
    ) -> None:
        width = None if narrow_band_width is None else float(narrow_band_width)
        if width is not None and (not np.isfinite(width) or width < 0.0):
            raise ValueError("narrow_band_width must be finite and nonnegative.")
        if enclosure is None:
            if enclosure_geometry is not None:
                raise ValueError(
                    "enclosure_geometry requires an exact-SDF enclosure certificate."
                )
            enclosure_record = None
        else:
            if not isinstance(enclosure, ExactSDFEnclosureCertificate):
                raise TypeError("enclosure must be ExactSDFEnclosureCertificate or None.")
            if not isinstance(enclosure_geometry, CompiledGeometry):
                raise TypeError(
                    "An enclosure certificate requires its exact compiled geometry owner."
                )
            if enclosure.field != enclosure_geometry.field_certificate:
                raise ValueError(
                    "The enclosure certificate field does not match its geometry owner."
                )
            if not bool(np.asarray(enclosure_geometry.validity().accepted)):
                raise ValueError(
                    "The enclosure geometry owner must have accepted validity evidence."
                )
            enclosure_record = {
                "evaluation_error": enclosure.field.evaluation_error,
                "lipschitz_upper_bound": enclosure.field.lipschitz_upper_bound,
                "geometry_owner": canonical_fingerprint(
                    {
                        "kernel_type": (
                            f"{type(enclosure_geometry.kernel).__module__}."
                            f"{type(enclosure_geometry.kernel).__qualname__}"
                        ),
                        "schema": [
                            {
                                "parameter_id": str(spec.parameter_id),
                                "shape": list(spec.shape),
                                "dtype": spec.dtype,
                                "role": spec.role,
                                "physical_scale": spec.physical_scale,
                                "bounds": list(spec.bounds),
                                "trainable": spec.trainable,
                            }
                            for spec in enclosure_geometry.schema.specs
                        ],
                        "arrays": array_tree_fingerprint(enclosure_geometry),
                    }
                ),
            }
        self.grid = grid
        self.enclosure = enclosure
        self.enclosure_geometry = enclosure_geometry
        self.narrow_band_width = width
        self.plan_id = canonical_fingerprint(
            {
                "kind": "voxel-geometry-sampling-plan",
                "grid_id": grid.grid_id,
                "enclosure": enclosure_record,
                "narrow_band_width": width,
            }
        )

    @checked
    def sample(self, geometry: CompiledGeometry, /) -> PreparedVoxelGeometrySamples:
        if geometry.ambient_dimension != self.grid.dimension:
            raise ValueError("Geometry and voxel dimensions disagree.")
        centers = self.grid.voxel_centers()
        flat_centers = centers.reshape((-1, self.grid.dimension))
        if self.enclosure is not None:
            owner_matches = eqx.tree_equal(
                self.enclosure_geometry,
                geometry,
                typematch=True,
            )
            flat_centers = eqx.error_if(
                flat_centers,
                ~jnp.asarray(owner_matches, dtype=jnp.bool_),
                "SDF enclosure evidence does not belong to the sampled geometry.",
            )
        sampled = geometry.boundary_field(flat_centers).reshape(
            (self.grid.brick_capacity, self.grid.voxels_per_brick)
        )
        active = self.grid.voxel_active & self.grid.brick_groups.group_active[:, None]
        sampled = jnp.where(active, sampled, 0.0)
        finite_samples = active & jnp.isfinite(sampled)
        finite = jnp.all(~active | finite_samples)
        if self.enclosure is None:
            lower = jnp.where(active, -jnp.inf, 0.0)
            upper = jnp.where(active, jnp.inf, 0.0)
            sign_certified = jnp.zeros_like(active)
            enclosure_width = jnp.asarray(jnp.inf, dtype=sampled.dtype)
        else:
            cell_width = (
                jnp.asarray(self.grid.address_plan.upper, dtype=sampled.dtype)
                - jnp.asarray(self.grid.address_plan.lower, dtype=sampled.dtype)
            ) / self.grid.address_plan.resolution
            radius = 0.5 * jnp.sqrt(jnp.sum(cell_width**2))
            enclosure_field = self.enclosure.field
            # ExactSDFEnclosureCertificate validates that both bounds are declared.
            evaluation_error = cast(float, enclosure_field.evaluation_error)
            lipschitz_upper_bound = cast(float, enclosure_field.lipschitz_upper_bound)
            error = jnp.asarray(
                evaluation_error + lipschitz_upper_bound * radius,
                dtype=sampled.dtype,
            )
            lower = jnp.where(active, sampled - error, 0.0)
            upper = jnp.where(active, sampled + error, 0.0)
            sign_certified = active & ((upper < 0.0) | (lower > 0.0))
            enclosure_width = 2.0 * error
        if self.narrow_band_width is None:
            narrow_band = active
        elif self.enclosure is None:
            narrow_band = active & (jnp.abs(sampled) <= self.narrow_band_width)
        else:
            narrow_band = active & (
                (lower <= self.narrow_band_width) & (upper >= -self.narrow_band_width)
            )
        field = SparseVoxelField(self.grid, sampled)
        certificate = FieldCertificate(
            zero_set_accuracy=ZeroSetAccuracy.APPROXIMATE,
            sign_reliability=(
                SignReliability.LOCAL
                if self.enclosure is not None
                else SignReliability.UNRELIABLE
            ),
            distance_semantics=(
                DistanceSemantics.APPROXIMATE
                if geometry.field_certificate.is_signed_distance
                else DistanceSemantics.LEVEL_SET
            ),
            regularity=FieldRegularity.PIECEWISE_SMOOTH,
            safe_step_factor=None,
            validity_region="sparse_voxel_support",
            parameter_differentiable=geometry.field_certificate.parameter_differentiable,
            provenance=(
                *geometry.field_certificate.provenance,
                "sparse_voxel_sampling",
            ),
        )
        active_samples = jnp.sum(active, dtype=jnp.int32)
        certified_samples = jnp.sum(sign_certified, dtype=jnp.int32)
        evidence = VoxelGeometrySamplingEvidence(
            active_samples=active_samples,
            finite_samples=jnp.sum(finite_samples, dtype=jnp.int32),
            certified_sign_samples=certified_samples,
            unresolved_samples=active_samples - certified_samples,
            maximum_enclosure_width=enclosure_width,
            finite=finite,
            successful=finite & self.grid.evidence.successful,
        )
        return PreparedVoxelGeometrySamples(
            field=field,
            lower_bounds=lower,
            upper_bounds=upper,
            sign_certified=sign_certified,
            narrow_band=narrow_band,
            evidence=evidence,
            certificate=certificate,
            sampling_id=canonical_fingerprint(
                {
                    "kind": "prepared-voxel-geometry-samples",
                    "plan": self.plan_id,
                    "geometry_kernel": type(geometry.kernel).__name__,
                }
            ),
        )

    @checked
    def sample_level_set(
        self, geometry: CompiledGeometry, /
    ) -> PreparedVoxelGeometrySamples:
        """Sample a field expressly for piecewise-smooth level-set queries.

        Sample values, narrow-band selection and exact-source sign enclosures
        retain the semantics of :meth:`sample`. The interpolated field has
        ``LEVEL_SET`` magnitude semantics regardless of the source certificate;
        source enclosures do not authorize an interpolant safe-step factor.
        """
        samples = self.sample(geometry)
        return PreparedVoxelGeometrySamples(
            field=samples.field,
            lower_bounds=samples.lower_bounds,
            upper_bounds=samples.upper_bounds,
            sign_certified=samples.sign_certified,
            narrow_band=samples.narrow_band,
            evidence=samples.evidence,
            certificate=level_set_interpolation_certificate(samples.certificate),
            sampling_id=canonical_fingerprint(
                {
                    "kind": "prepared-voxel-level-set-samples",
                    "source_sampling_id": samples.sampling_id,
                }
            ),
        )


@checked
def sample_quantized_subgrid_sdf_from_geometry(
    source: CompiledGeometry | TriangleBVH,
    plan: QuantizedSubgridSDFPlan = QuantizedSubgridSDFPlan(),
    /,
) -> PreparedQuantizedSubgridSDF:
    """Sample a 3-D ``CompiledGeometry`` or ``TriangleBVH`` into a quantized subgrid SDF.

    Bridges geometry owners and the two-level coarse-plus-sparse quantized
    narrow-band SDF representation in ``phydrax.discretization.spatial._sdf_subgrid``.
    """
    return build_quantized_subgrid_sdf(source, plan)


__all__ = [
    "PreparedVoxelGeometrySamples",
    "VoxelGeometrySamplingEvidence",
    "VoxelGeometrySamplingPlan",
    "sample_quantized_subgrid_sdf_from_geometry",
]
