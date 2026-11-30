#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._sharp_measures import SharpMeasureFidelity
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import nonnegative_integer, positive_integer, real_number_array
from ...linalg import AbstractLinearOperator
from ...typing import checked, parse
from ._generic import IntegrationDomain


class EmbeddedQuadrature(StrictModule, NonTrainableState):
    """Fixed-capacity cut-cell points, weights, and validity over a cell domain."""

    domain: IntegrationDomain
    reference_points: Array
    reference_weights: Array
    valid: Array
    classification_version: str = eqx.field(static=True)
    quadrature_id: str = eqx.field(static=True)

    def __init__(
        self,
        domain: IntegrationDomain,
        reference_points: ArrayLike,
        reference_weights: ArrayLike,
        valid: ArrayLike,
        /,
        *,
        classification_version: str,
    ) -> None:
        if not isinstance(domain, IntegrationDomain) or domain.kind != "cell":
            raise ValueError("Embedded quadrature requires a cell IntegrationDomain.")
        points = np.asarray(reference_points, dtype=np.float64)
        weights = np.asarray(reference_weights, dtype=np.float64)
        valid_ = np.asarray(valid, dtype=np.bool_)
        if (
            points.ndim != 3
            or weights.shape != points.shape[:2]
            or valid_.shape != weights.shape
        ):
            raise ValueError("Embedded points/weights/validity have incompatible shapes.")
        if points.shape[0] != domain.entity_indices.size:
            raise ValueError(
                "Embedded quadrature requires one point bank per domain cell."
            )
        if (
            np.any(~np.isfinite(points[valid_]))
            or np.any(~np.isfinite(weights[valid_]))
            or np.any(weights[valid_] < 0.0)
        ):
            raise ValueError(
                "Active embedded quadrature entries must be finite and non-negative."
            )
        version = str(classification_version)
        if not version:
            raise ValueError("classification_version must be non-empty.")
        self.domain = domain
        self.reference_points = jnp.asarray(points)
        self.reference_weights = jnp.asarray(weights)
        self.valid = jnp.asarray(valid_)
        self.classification_version = version
        self.quadrature_id = canonical_fingerprint(
            {
                "kind": "embedded-finite-element-quadrature",
                "domain": domain.domain_id,
                "points": array_tree_fingerprint(points),
                "weights": array_tree_fingerprint(weights),
                "valid": array_tree_fingerprint(valid_),
                "classification_version": version,
            }
        )


class FiniteElementEnrichment(StrictModule, NonTrainableState):
    """Explicit cell activation and pure reference enrichment evaluator."""

    evaluator: Callable
    active_cells: Array
    local_enrichment_count: int = eqx.field(static=True)
    enrichment_id: str = eqx.field(static=True)

    def __init__(
        self,
        evaluator: Callable,
        active_cells: ArrayLike,
        local_enrichment_count: int,
        /,
        *,
        enrichment_id: str,
    ) -> None:
        active = np.asarray(active_cells, dtype=np.bool_)
        count = int(local_enrichment_count)
        identifier = str(enrichment_id)
        if not callable(evaluator) or active.ndim != 1 or count <= 0 or not identifier:
            raise ValueError("Enrichment evaluator, activation, count, or ID is invalid.")
        self.evaluator = evaluator
        self.active_cells = jnp.asarray(active)
        self.local_enrichment_count = count
        self.enrichment_id = identifier

    def evaluate(self, points: ArrayLike, /) -> Array:
        values = jnp.asarray(self.evaluator(jnp.asarray(points)))
        if values.shape[-1] != self.local_enrichment_count:
            raise ValueError("Enrichment evaluator returned the wrong local width.")
        return values


class MultiscaleFiniteElementBasis(StrictModule, NonTrainableState):
    """Offline coarse-to-fine basis represented by an existing linear operator."""

    prolongation: AbstractLinearOperator
    coefficient_version: str = eqx.field(static=True)
    basis_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        prolongation: AbstractLinearOperator,
        coefficient_version: str,
        /,
    ) -> None:
        version = str(coefficient_version)
        if not version:
            raise ValueError("coefficient_version must be non-empty.")
        self.prolongation = prolongation
        self.coefficient_version = version
        self.basis_id = canonical_fingerprint(
            {
                "kind": "multiscale-finite-element-basis",
                "prolongation": prolongation.operator_id,
                "coefficient_version": version,
            }
        )


@final
class EmbeddedSurfaceQuadrature(StrictModule, NonTrainableState):
    """Fixed-capacity cut-interface points, physical weights, and outward unit normals."""

    domain: IntegrationDomain
    reference_points: Array
    physical_weights: Array
    outward_normals: Array
    valid: Array
    fidelity: SharpMeasureFidelity = eqx.field(static=True)
    classification_version: str = eqx.field(static=True)
    quadrature_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        domain: IntegrationDomain,
        reference_points: ArrayLike,
        physical_weights: ArrayLike,
        outward_normals: ArrayLike,
        valid: ArrayLike,
        /,
        *,
        fidelity: SharpMeasureFidelity = SharpMeasureFidelity.EXACT,
        classification_version: str,
    ) -> None:
        if domain.kind != "cell":
            raise ValueError(
                "Embedded surface quadrature requires a cell IntegrationDomain."
            )
        fidelity_ = parse(fidelity, SharpMeasureFidelity, "fidelity")
        points = real_number_array(reference_points, "reference_points")
        weights = real_number_array(physical_weights, "physical_weights")
        normals = real_number_array(outward_normals, "outward_normals")
        valid_ = np.asarray(valid, dtype=np.bool_)
        if (
            points.ndim != 3
            or points.shape[2] == 0
            or weights.shape != points.shape[:2]
            or normals.shape != points.shape
            or valid_.shape != weights.shape
        ):
            raise ValueError(
                "Embedded surface points, weights, normals, and validity have incompatible shapes."
            )
        if points.shape[0] != domain.entity_indices.size:
            raise ValueError(
                "Embedded surface quadrature requires one point bank per domain cell."
            )
        if np.any(valid_):
            active_points = points[valid_]
            active_weights = weights[valid_]
            active_normals = normals[valid_]
            if (
                np.any(~np.isfinite(active_points))
                or np.any(~np.isfinite(active_weights))
                or np.any(~np.isfinite(active_normals))
                or np.any(active_weights < 0.0)
            ):
                raise ValueError(
                    "Active embedded surface quadrature entries must be finite and non-negative."
                )
            normal_norms = np.linalg.norm(active_normals, axis=-1)
            if np.any(np.abs(normal_norms - 1.0) > 1.0e-8):
                raise ValueError(
                    "Active embedded surface quadrature normals must be unit vectors."
                )
        version = str(classification_version)
        if not version:
            raise ValueError("classification_version must be non-empty.")
        self.domain = domain
        self.reference_points = jnp.asarray(points, dtype=jnp.float64)
        self.physical_weights = jnp.asarray(weights, dtype=jnp.float64)
        self.outward_normals = jnp.asarray(normals, dtype=jnp.float64)
        self.valid = jnp.asarray(valid_, dtype=jnp.bool_)
        self.fidelity = fidelity_
        self.classification_version = version
        self.quadrature_id = canonical_fingerprint(
            {
                "kind": "embedded-finite-element-surface-quadrature",
                "domain": domain.domain_id,
                "points": array_tree_fingerprint(points),
                "weights": array_tree_fingerprint(weights),
                "normals": array_tree_fingerprint(normals),
                "valid": array_tree_fingerprint(valid_),
                "fidelity": fidelity_.value,
                "classification_version": version,
            }
        )


@final
class EmbeddedQuadratureBucket(StrictModule, NonTrainableState):
    """Deterministic capacity-bucketing policy for static-shape embedded quadrature."""

    minimum_capacity: int = eqx.field(static=True)
    power_of_two: bool = eqx.field(static=True)
    bucket_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        minimum_capacity: int = 1,
        power_of_two: bool = True,
    ) -> None:
        min_cap = positive_integer(minimum_capacity, "minimum_capacity")
        if not isinstance(power_of_two, bool):
            raise TypeError("power_of_two must be a bool.")
        self.minimum_capacity = min_cap
        self.power_of_two = power_of_two
        self.bucket_id = canonical_fingerprint(
            {
                "kind": "embedded-quadrature-bucket",
                "minimum_capacity": min_cap,
                "power_of_two": power_of_two,
            }
        )

    def capacity_for(self, required_count: int, /) -> int:
        """Return the deterministic static capacity bucket for ``required_count``."""
        count = nonnegative_integer(required_count, "required_count")
        target = max(self.minimum_capacity, count)
        if self.power_of_two:
            return 1 << (target - 1).bit_length()
        return target

    def pack_quadrature(
        self,
        domain: IntegrationDomain,
        points_per_cell: Sequence[ArrayLike],
        weights_per_cell: Sequence[ArrayLike],
        /,
        *,
        classification_version: str,
    ) -> EmbeddedQuadrature:
        """Pack per-cell volume quadrature rules according to this capacity policy."""
        return bucket_embedded_quadrature(
            domain,
            points_per_cell,
            weights_per_cell,
            classification_version=classification_version,
            bucket=self,
        )

    def pack_surface_quadrature(
        self,
        domain: IntegrationDomain,
        points_per_cell: Sequence[ArrayLike],
        weights_per_cell: Sequence[ArrayLike],
        normals_per_cell: Sequence[ArrayLike],
        /,
        *,
        fidelity: SharpMeasureFidelity = SharpMeasureFidelity.EXACT,
        classification_version: str,
    ) -> EmbeddedSurfaceQuadrature:
        """Pack per-cell surface quadrature rules according to this capacity policy."""
        return bucket_embedded_surface_quadrature(
            domain,
            points_per_cell,
            weights_per_cell,
            normals_per_cell,
            fidelity=fidelity,
            classification_version=classification_version,
            bucket=self,
        )


def _resolve_bucket_capacity(
    required_count: int,
    capacity: int | None,
    bucket: EmbeddedQuadratureBucket | None,
    /,
) -> int:
    if capacity is not None and bucket is not None:
        raise ValueError("Specify either capacity or bucket, not both.")
    if capacity is not None:
        cap = positive_integer(capacity, "capacity")
        if required_count > cap:
            raise ValueError(
                f"Per-cell quadrature count {required_count} exceeds bucket capacity {cap}."
            )
        return cap
    policy = EmbeddedQuadratureBucket() if bucket is None else bucket
    return policy.capacity_for(required_count)


def _normalize_per_cell_points_and_weights(
    domain: IntegrationDomain,
    points_per_cell: Sequence[ArrayLike],
    weights_per_cell: Sequence[ArrayLike],
    /,
) -> tuple[list[np.ndarray], list[np.ndarray], int, int]:
    if domain.kind != "cell":
        raise ValueError(
            "Embedded quadrature bucketing requires a cell IntegrationDomain."
        )
    cell_count = domain.entity_indices.size
    if cell_count == 0:
        raise ValueError(
            "Embedded quadrature bucketing requires a non-empty cell domain."
        )
    if len(points_per_cell) != cell_count or len(weights_per_cell) != cell_count:
        raise ValueError(
            "Per-cell points and weights sequences must match the domain cell count."
        )
    parsed_points: list[np.ndarray] = []
    parsed_weights: list[np.ndarray] = []
    dimension: int | None = None
    max_count = 0
    for cell_points, cell_weights in zip(points_per_cell, weights_per_cell, strict=True):
        pts = real_number_array(cell_points, "points_per_cell")
        wts = real_number_array(cell_weights, "weights_per_cell")
        if pts.ndim != 2 or pts.shape[1] == 0 or wts.shape != (pts.shape[0],):
            raise ValueError(
                "Each cell must provide (q_c, d) points and matching (q_c,) weights."
            )
        if dimension is None:
            dimension = pts.shape[1]
        elif pts.shape[1] != dimension:
            raise ValueError("All cells must share one reference coordinate dimension.")
        max_count = max(max_count, pts.shape[0])
        parsed_points.append(pts)
        parsed_weights.append(wts)
    if dimension is None:
        raise ValueError(
            "Embedded quadrature bucketing requires a non-empty cell domain."
        )
    return parsed_points, parsed_weights, dimension, max_count


@checked
def bucket_embedded_quadrature(
    domain: IntegrationDomain,
    points_per_cell: Sequence[ArrayLike],
    weights_per_cell: Sequence[ArrayLike],
    /,
    *,
    classification_version: str,
    capacity: int | None = None,
    bucket: EmbeddedQuadratureBucket | None = None,
) -> EmbeddedQuadrature:
    """Pack variable-count per-cell quadrature points and weights into a static bucket."""
    parsed_points, parsed_weights, dimension, max_count = (
        _normalize_per_cell_points_and_weights(domain, points_per_cell, weights_per_cell)
    )
    q_cap = _resolve_bucket_capacity(max_count, capacity, bucket)
    cell_count = len(parsed_points)
    packed_points = np.zeros((cell_count, q_cap, dimension), dtype=np.float64)
    packed_weights = np.zeros((cell_count, q_cap), dtype=np.float64)
    packed_valid = np.zeros((cell_count, q_cap), dtype=np.bool_)
    for cell_idx, (pts, wts) in enumerate(
        zip(parsed_points, parsed_weights, strict=True)
    ):
        count = pts.shape[0]
        if count > 0:
            packed_points[cell_idx, :count, :] = pts
            packed_weights[cell_idx, :count] = wts
            packed_valid[cell_idx, :count] = True
    return EmbeddedQuadrature(
        domain,
        packed_points,
        packed_weights,
        packed_valid,
        classification_version=classification_version,
    )


@checked
def bucket_embedded_surface_quadrature(
    domain: IntegrationDomain,
    points_per_cell: Sequence[ArrayLike],
    weights_per_cell: Sequence[ArrayLike],
    normals_per_cell: Sequence[ArrayLike],
    /,
    *,
    fidelity: SharpMeasureFidelity = SharpMeasureFidelity.EXACT,
    classification_version: str,
    capacity: int | None = None,
    bucket: EmbeddedQuadratureBucket | None = None,
) -> EmbeddedSurfaceQuadrature:
    """Pack variable-count per-cell surface quadrature rules into a static bucket."""
    parsed_points, parsed_weights, dimension, max_count = (
        _normalize_per_cell_points_and_weights(domain, points_per_cell, weights_per_cell)
    )
    cell_count = len(parsed_points)
    if len(normals_per_cell) != cell_count:
        raise ValueError(
            "Per-cell outward normals sequence must match the domain cell count."
        )
    parsed_normals: list[np.ndarray] = []
    for pts, cell_normals in zip(parsed_points, normals_per_cell, strict=True):
        norms = real_number_array(cell_normals, "normals_per_cell")
        if norms.shape != pts.shape:
            raise ValueError(
                "Each cell's outward normals must match its surface points shape."
            )
        parsed_normals.append(norms)
    q_cap = _resolve_bucket_capacity(max_count, capacity, bucket)
    packed_points = np.zeros((cell_count, q_cap, dimension), dtype=np.float64)
    packed_weights = np.zeros((cell_count, q_cap), dtype=np.float64)
    packed_normals = np.zeros((cell_count, q_cap, dimension), dtype=np.float64)
    packed_valid = np.zeros((cell_count, q_cap), dtype=np.bool_)
    for cell_idx, (pts, wts, norms) in enumerate(
        zip(parsed_points, parsed_weights, parsed_normals, strict=True)
    ):
        count = pts.shape[0]
        if count > 0:
            packed_points[cell_idx, :count, :] = pts
            packed_weights[cell_idx, :count] = wts
            packed_normals[cell_idx, :count, :] = norms
            packed_valid[cell_idx, :count] = True
    return EmbeddedSurfaceQuadrature(
        domain,
        packed_points,
        packed_weights,
        packed_normals,
        packed_valid,
        fidelity=fidelity,
        classification_version=classification_version,
    )


__all__ = [
    "EmbeddedQuadrature",
    "EmbeddedQuadratureBucket",
    "EmbeddedSurfaceQuadrature",
    "FiniteElementEnrichment",
    "MultiscaleFiniteElementBasis",
    "bucket_embedded_quadrature",
    "bucket_embedded_surface_quadrature",
]
