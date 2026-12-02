"""Collect bounded physical-domain samples without restarting a host design stream."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._sampling import (
    DesignLike,
    HammersleyDesign,
    host_design_factory,
    resolve_design,
    seed_from_key,
)
from ..geometry._sampling import RejectionSamplingPlan, SamplingReport, SamplingResult
from ..typing import PRNGKey


class DesignSupport(Enum):
    INTERIOR = "interior"
    FACES = "faces"
    ENDPOINTS = "endpoints"


def _proposal(
    rng: np.random.Generator,
    sampler: DesignLike,
    lower: np.ndarray,
    upper: np.ndarray,
    support: DesignSupport,
) -> Callable[[int], np.ndarray]:
    dimension = lower.size
    if support is DesignSupport.ENDPOINTS:
        return lambda size: rng.choice(np.array([0.0, 1.0]), size=(size, 1))
    if support is DesignSupport.INTERIOR:
        return host_design_factory(sampler, dimension=dimension, seed=rng)
    if support is not DesignSupport.FACES:
        raise ValueError("Unknown design support.")
    design = host_design_factory(sampler, dimension=max(1, dimension - 1), seed=rng)
    # Each face has area proportional to 1/width along its excluded axis.
    # The common volume can overflow even when every probability is representable.
    lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    with np.errstate(over="ignore"):
        widths = hi - lo
    mantissa, exponent = np.frexp(widths)
    overflow = np.isinf(widths)
    if np.any(overflow):
        mantissa[overflow], halves = np.frexp(0.5 * hi[overflow] - 0.5 * lo[overflow])
        exponent[overflow] = halves + 1
    areas = np.repeat(np.ldexp(1.0 / mantissa, exponent.min() - exponent), 2)
    probabilities = areas / areas.sum()
    columns = np.arange(dimension)

    def propose(size: int) -> np.ndarray:
        faces = rng.choice(2 * dimension, size=size, p=probabilities)
        axes = faces[:, None] // 2
        unit = design(size)
        indices = np.maximum(columns - (columns >= axes), 0)
        return np.where(
            columns == axes,
            (faces % 2)[:, None],
            np.take_along_axis(unit, indices, axis=1),
        )

    return propose


def _place_design(unit: Array, lower: Array, upper: Array, /) -> Array:
    lo, hi = lower[None, :].astype(unit.dtype), upper[None, :].astype(unit.dtype)
    width = hi - lo
    value = jnp.where(
        jnp.isfinite(width), lo + unit * width, (1.0 - unit) * lo + unit * hi
    )
    return jnp.where(unit == 0.0, lo, jnp.where(unit == 1.0, hi, value)).astype(
        lower.dtype
    )


@jax.custom_jvp
def _accepted_placement(
    accepted: Array, unit: Array, lower: Array, upper: Array, /
) -> Array:
    """Use the predicate's exact physical values, with fixed-design endpoint sensitivity."""
    return accepted


@_accepted_placement.defjvp
def _accepted_placement_jvp(
    primals: tuple[Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array],
    /,
) -> tuple[Array, Array]:
    accepted, unit, _, _ = primals
    _, _, dl, du = tangents
    tangent = (1.0 - unit) * dl[None, :].astype(unit.dtype) + unit * du[None, :].astype(
        unit.dtype
    )
    return accepted, tangent.astype(accepted.dtype)


def sample_design(
    lower: Array,
    upper: Array,
    count: int,
    support: DesignSupport,
    /,
    *,
    sampler: DesignLike,
    where: Callable[[Array], ArrayLike] | None,
    key: PRNGKey,
    plan: RejectionSamplingPlan | None,
) -> SamplingResult:
    if count < 0:
        raise ValueError("Sample count must be nonnegative.")
    if (
        where is not None
        and support is not DesignSupport.ENDPOINTS
        and isinstance(resolve_design(sampler), HammersleyDesign)
    ):
        raise ValueError(
            "Hammersley is count-dependent and cannot be used with a rejection "
            "filter; use a prefix-stable or randomized sampler."
        )
    limit = (
        RejectionSamplingPlan(proposals_per_round=max(1, count)) if plan is None else plan
    )
    if not isinstance(limit, RejectionSamplingPlan):
        raise TypeError("plan must be a RejectionSamplingPlan or None.")
    if count > limit.proposals_per_round:
        raise ValueError("The first design draw exceeds proposals_per_round.")
    if count * (1 if where is None else limit.maximum_rounds) > np.iinfo(np.int32).max:
        raise ValueError("Design proposal budget exceeds the report counter capacity.")
    dimension = lower.size
    dtype = lower.dtype
    reference_dtype = jax.dtypes.canonicalize_dtype(jnp.float64)

    def collect(
        lo: np.ndarray,
        hi: np.ndarray,
        random_key: ArrayLike,
        predicate: Callable[[Array], ArrayLike] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        rng = np.random.default_rng(seed_from_key(random_key))
        draw = _proposal(rng, sampler, lo, hi, support)
        bank = np.zeros((count, dimension), dtype=reference_dtype)
        admitted_points = (
            None if predicate is None else np.zeros((count, dimension), dtype=dtype)
        )
        accepted = proposed = rounds = 0
        accept = None if predicate is None else jax.vmap(predicate)
        while accepted < count and rounds < limit.maximum_rounds:
            batch = draw(count - accepted).astype(reference_dtype, copy=False)
            proposed += batch.shape[0]
            rounds += 1
            if accept is not None and admitted_points is not None:
                physical = _place_design(
                    jnp.asarray(batch), jnp.asarray(lo), jnp.asarray(hi)
                )
                mask = np.asarray(accept(physical), dtype=np.bool_).reshape(
                    (batch.shape[0],)
                )
                batch = batch[mask]
                admitted_points[accepted : accepted + batch.shape[0]] = np.asarray(
                    physical
                )[mask]
            bank[accepted : accepted + batch.shape[0]] = batch
            accepted += batch.shape[0]
        return (
            bank,
            np.asarray((accepted, proposed, rounds), dtype=np.int32),
            admitted_points,
        )

    unit, counts, admitted_points = eqx.filter_pure_callback(
        collect,
        jax.lax.stop_gradient(lower),
        jax.lax.stop_gradient(upper),
        key,
        jax.tree.map(
            lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_array(leaf) else leaf,
            where,
        ),
        result_shape_dtypes=(
            jax.ShapeDtypeStruct((count, dimension), reference_dtype),
            jax.ShapeDtypeStruct((3,), np.int32),
            None if where is None else jax.ShapeDtypeStruct((count, dimension), dtype),
        ),
        vmap_method="sequential",
    )
    valid = jnp.arange(count, dtype=jnp.int32) < counts[0]
    physical = (
        _place_design(unit, lower, upper)
        if admitted_points is None
        else _accepted_placement(admitted_points, unit, lower, upper)
    )
    return SamplingResult(
        jnp.where(valid[:, None], physical, 0.0),
        valid,
        SamplingReport(
            requested=count, accepted=counts[0], proposed=counts[1], rounds=counts[2]
        ),
    )
