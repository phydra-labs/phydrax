#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from functools import partial
from typing import final, Literal

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from .._numerics._quadrature_rules import gauss_legendre_data
from .._strict import StrictModule
from ..typing import checked, PRNGKey
from ._atlas import BoundaryAtlas


_ATLAS_QUADRATURE_CHUNK_SIZE = 16_384


@partial(jax.jit, static_argnums=(3, 4))
def _integrate_atlas_quadrature(
    atlas: BoundaryAtlas,
    nodes: Array,
    weights: Array,
    order: int,
    dimension: int,
    /,
) -> tuple[Array, Array]:
    """Integrate complete chart rules in bounded, lexicographic JAX chunks."""
    point_count = order**dimension
    chunk_size = min(_ATLAS_QUADRATURE_CHUNK_SIZE, point_count)
    chunk_count = (point_count + chunk_size - 1) // chunk_size
    offsets = jnp.arange(chunk_size, dtype=jnp.int32)

    def integrate_chart(chart: Array) -> tuple[Array, Array]:
        def integrate_chunk(
            state: tuple[Array, ...],
            scan_input: None,
        ) -> tuple[tuple[Array, ...], None]:
            del scan_input
            start_digits, measure, peak_density, seed_reference = state
            indices = jnp.broadcast_to(start_digits[None, :], (chunk_size, dimension))
            carry = offsets
            for axis in range(dimension - 1, -1, -1):
                value = indices[:, axis] + carry
                indices = indices.at[:, axis].set(value % order)
                carry = value // order
            valid = carry == 0
            reference = nodes[indices]
            reference_weights = jnp.prod(weights[indices], axis=-1)
            chart_indices = jnp.full((chunk_size,), chart, dtype=jnp.int32)
            density = atlas.jacobian(chart_indices, reference)
            active = atlas.reference_mask(chart_indices, reference)
            density = jnp.where(
                active & atlas.seam_owner[chart],
                density,
                0.0,
            )
            # JAX reduces each contiguous chunk with its native tree; chunk
            # totals accumulate in lexicographic order. This changes the
            # reduction grouping, but not the complete chart/point sequence.
            measure = measure + jnp.sum(
                jnp.where(valid, density, 0.0) * reference_weights
            )
            seed_density = jnp.where(valid, density, -jnp.inf)
            local_seed_index = jnp.argmax(seed_density)
            local_peak = seed_density[local_seed_index]
            replace_seed = local_peak > peak_density
            peak_density = jnp.where(replace_seed, local_peak, peak_density)
            seed_reference = jnp.where(
                replace_seed,
                reference[local_seed_index],
                seed_reference,
            )
            next_digits = start_digits
            next_carry = jnp.asarray(chunk_size, dtype=jnp.int32)
            for axis in range(dimension - 1, -1, -1):
                value = next_digits[axis] + next_carry
                next_digits = next_digits.at[axis].set(value % order)
                next_carry = value // order
            return (
                next_digits,
                measure,
                peak_density,
                seed_reference,
            ), None

        initial = (
            jnp.zeros((dimension,), dtype=jnp.int32),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(-jnp.inf, dtype=jnp.float64),
            jnp.zeros((dimension,), dtype=nodes.dtype),
        )
        final_state = jax.lax.scan(
            integrate_chunk,
            initial,
            xs=None,
            length=chunk_count,
        )[0]
        return final_state[1], final_state[3]

    chart_results = jax.lax.map(
        integrate_chart,
        jnp.arange(atlas.num_charts, dtype=jnp.int32),
    )
    return chart_results[0], chart_results[1]


@final
class GeometryMeasurePartition(StrictModule):
    """A finite simplex partition of a geometric measure.

    ``vertices`` has shape ``(num_strata, simplex_size, spatial_dim)``. Segments
    represent boundary arclength; triangles represent planar area or surface area.
    ``measures`` stores the physical measure of every stratum.
    """

    vertices: Array
    measures: Array
    kind: Literal["segment", "triangle"]

    def __init__(
        self,
        vertices: Array,
        measures: Array,
        *,
        kind: Literal["segment", "triangle"],
    ) -> None:
        vertices_ = jnp.asarray(vertices, dtype=jnp.float64)
        measures_ = jnp.asarray(measures, dtype=jnp.float64).reshape((-1,))
        simplex_size = 2 if kind == "segment" else 3
        if vertices_.ndim != 3 or vertices_.shape[1] != simplex_size:
            raise ValueError(
                f"{kind!r} partition vertices must have shape (num_strata, {simplex_size}, spatial_dim)."
            )
        if vertices_.shape[0] == 0:
            raise ValueError(
                "Geometry measure partitions must contain at least one stratum."
            )
        if measures_.shape != vertices_.shape[:1]:
            raise ValueError("Partition measures must have shape (num_strata,).")
        if bool(jnp.any(~jnp.isfinite(measures_))) or bool(jnp.any(measures_ <= 0.0)):
            raise ValueError("Partition measures must be finite and strictly positive.")
        self.vertices = vertices_
        self.measures = measures_
        self.kind = kind

    @property
    def num_strata(self) -> int:
        return self.measures.shape[0]

    @property
    def total_measure(self) -> Array:
        return jnp.sum(self.measures)

    def sample(
        self,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        stratum_weights: Array | None = None,
        minimum_per_stratum: int = 0,
    ) -> tuple[Array, Array, Array]:
        """Sample a fixed-size stratified rule.

        Returns ``(points, stratum_index, base_mass)``. ``base_mass`` is the
        normalized physical measure represented by each sampled point and sums
        to one. Allocation uses largest remainders, so calls are fixed-shape and
        deterministic apart from point locations and final row order.
        """
        n = int(num_points)
        minimum = int(minimum_per_stratum)
        if n <= 0:
            raise ValueError("num_points must be positive.")
        if minimum < 0:
            raise ValueError("minimum_per_stratum must be non-negative.")
        if n < minimum * self.num_strata:
            raise ValueError(
                f"num_points={n} cannot allocate minimum_per_stratum={minimum} across {self.num_strata} strata."
            )

        target_mass = self.measures / self.total_measure
        if stratum_weights is None:
            allocation_mass = target_mass
        else:
            weights = jnp.asarray(stratum_weights, dtype=jnp.float64).reshape((-1,))
            if weights.shape != self.measures.shape:
                raise ValueError("stratum_weights must have shape (num_strata,).")
            weights = jnp.maximum(jnp.nan_to_num(weights, nan=0.0), 0.0)
            allocation_mass = target_mass * weights
            allocation_mass = jnp.where(
                jnp.sum(allocation_mass) > 0.0,
                allocation_mass / jnp.sum(allocation_mass),
                target_mass,
            )

        remaining = n - minimum * self.num_strata
        quotas = allocation_mass * remaining
        extras = jnp.floor(quotas).astype(jnp.int32)
        leftover = remaining - int(jnp.sum(extras))
        order = jnp.argsort(quotas - extras)[::-1]
        extras = extras.at[order[:leftover]].add(1)
        counts = extras + minimum
        strata = jnp.repeat(
            jnp.arange(self.num_strata, dtype=jnp.int32),
            counts,
            total_repeat_length=n,
        )

        vertices = self.vertices[strata]
        location_key, order_key = jr.split(key)
        if self.kind == "segment":
            coordinate = jr.uniform(location_key, (n, 1), dtype=vertices.dtype)
            points = vertices[:, 0] + coordinate * (vertices[:, 1] - vertices[:, 0])
        else:
            coordinate = jr.uniform(location_key, (n, 2), dtype=vertices.dtype)
            coordinate = jnp.where(
                jnp.sum(coordinate, axis=1, keepdims=True) > 1.0,
                1.0 - coordinate,
                coordinate,
            )
            points = (
                vertices[:, 0]
                + coordinate[:, :1] * (vertices[:, 1] - vertices[:, 0])
                + coordinate[:, 1:] * (vertices[:, 2] - vertices[:, 0])
            )

        represented = target_mass[strata] / counts[strata]
        represented = represented / jnp.sum(represented)
        permutation = jr.permutation(order_key, n)
        return points[permutation], strata[permutation], represented[permutation]


@final
class BoundaryAtlasPartition(StrictModule):
    """Physical-measure strata induced by a representation-independent atlas."""

    atlas: BoundaryAtlas
    measures: Array
    seed_reference: Array
    candidate_count: int

    @checked
    def __init__(
        self,
        atlas: BoundaryAtlas,
        *,
        quadrature_order: int = 12,
        candidate_count: int = 64,
    ) -> None:
        if quadrature_order < 2 or candidate_count < 2:
            raise ValueError("quadrature_order and candidate_count must be at least two.")
        reference_dimension = atlas.reference_dimension
        if reference_dimension <= 0:
            raise ValueError("Boundary atlas reference dimension must be positive.")
        rule = gauss_legendre_data(quadrature_order)
        nodes = 0.5 * (jnp.asarray(rule.nodes, dtype=jnp.float64) + 1.0)
        weights = 0.5 * jnp.asarray(rule.weights, dtype=jnp.float64)
        measures, seed_reference = _integrate_atlas_quadrature(
            atlas,
            nodes,
            weights,
            int(quadrature_order),
            int(reference_dimension),
        )
        measures_host = np.asarray(measures)
        if np.any(~np.isfinite(measures_host)) or np.any(measures_host <= 0.0):
            raise ValueError(
                "Every selected atlas chart must have positive finite measure."
            )
        self.atlas = atlas
        self.measures = measures
        self.seed_reference = seed_reference
        self.candidate_count = int(candidate_count)

    @property
    def num_strata(self) -> int:
        return self.atlas.num_charts

    @property
    def total_measure(self) -> Array:
        return jnp.sum(self.measures)

    def sample(
        self,
        num_points: int,
        /,
        *,
        key: PRNGKey,
        stratum_weights: Array | None = None,
        minimum_per_stratum: int = 0,
    ) -> tuple[Array, Array, Array]:
        n = int(num_points)
        minimum = int(minimum_per_stratum)
        if n <= 0:
            raise ValueError("num_points must be positive.")
        if minimum < 0 or n < minimum * self.num_strata:
            raise ValueError("Requested points cannot satisfy minimum_per_stratum.")
        target_mass = self.measures / self.total_measure
        if stratum_weights is None:
            allocation_mass = target_mass
        else:
            weights = jnp.asarray(stratum_weights, dtype=jnp.float64).reshape((-1,))
            if weights.shape != self.measures.shape:
                raise ValueError("stratum_weights must have shape (num_strata,).")
            weighted = target_mass * jnp.maximum(jnp.nan_to_num(weights, nan=0.0), 0.0)
            allocation_mass = jnp.where(
                jnp.sum(weighted) > 0.0,
                weighted / jnp.sum(weighted),
                target_mass,
            )
        remaining = n - minimum * self.num_strata
        quotas = allocation_mass * remaining
        extras = jnp.floor(quotas).astype(jnp.int32)
        leftover = remaining - int(jnp.sum(extras))
        order = jnp.argsort(quotas - extras)[::-1]
        counts = extras.at[order[:leftover]].add(1) + minimum
        strata = jnp.repeat(
            jnp.arange(self.num_strata, dtype=jnp.int32),
            counts,
            total_repeat_length=n,
        )
        reference_key, selection_key, permutation_key = jr.split(key, 3)
        random_reference = jr.uniform(
            reference_key,
            (
                n,
                self.candidate_count - 1,
                self.atlas.reference_dimension,
            ),
            dtype=self.seed_reference.dtype,
        )
        candidates = jnp.concatenate(
            (self.seed_reference[strata, None, :], random_reference),
            axis=1,
        )
        candidate_charts = jnp.broadcast_to(strata[:, None], candidates.shape[:2])
        density = self.atlas.jacobian(candidate_charts, candidates)
        density = jnp.where(
            self.atlas.reference_mask(candidate_charts, candidates),
            density,
            0.0,
        )
        selection = jr.categorical(
            selection_key,
            jnp.log(jnp.maximum(density, jnp.finfo(density.dtype).tiny)),
            axis=1,
        )
        selected_reference = candidates[jnp.arange(n), selection]
        points = self.atlas.map(strata, selected_reference)
        represented = target_mass[strata] / counts[strata]
        represented = represented / jnp.sum(represented)
        permutation = jr.permutation(permutation_key, n)
        return points[permutation], strata[permutation], represented[permutation]


__all__ = ["BoundaryAtlasPartition", "GeometryMeasurePartition"]
