#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Coarse articulated tree sweeps with a native device-resident CUDA schedule.

Three primitives own the tree recurrences of the articulated-body algorithm:

* ``factor`` — the reverse articulated-inertia recurrence producing final
  articulated inertias, projected columns ``U_e = I^A S_e``, pivots
  ``D_e = S_eᵀ U_e``, absolute pivot scales ``|S_e|ᵀ|I^A||S_e|`` and reciprocal
  pivots (zero for fixed, nonfinite or exactly zero pivots);
* ``solve`` — one reverse plus one forward substitution of ``K`` independent
  right-hand-side columns through a prepared factor, with optional body bias
  forces and edge convective accelerations;
* ``reduce`` — one reverse traversal accumulating ``K`` independent body force
  columns into scalar edge efforts ``S_eᵀ f_child``.

Every primitive carries a leading world axis ``W``. Each numerical operand has
leading extent ``W`` or one; an extent of one is shared by every world and is
read in place, never copied per world. Public wrappers bind one world;
``jax.vmap`` folds mapped operands into the world axis so batched worlds bind
one native operation while unmapped factors stay shared. Topology indices are
shared ``(E,)`` or per-world ``(1 or W, E)``. Edges are visited in reverse
storage order by reverse sweeps and in storage order by forward sweeps; the
caller supplies a topological edge order.

``_*_world`` functions are the canonical JAX meanings and preserve the original
recurrence arithmetic and grouping. Index semantics are those of ``jnp``
scalar indexing: gathers normalize a negative index once and then clamp to the
body range; scatters normalize a negative index once and drop indices that
remain out of range. Nonfinite values propagate exactly as in the reference,
including through zero products, and columns never mix. Floating operands may
differ in dtype: each carry keeps its original dtype, every step computes in
the promoted type of its operands and rounds into its carry, and result types
are those of the reference.

On an admitted CUDA target (Ampere or newer, see
``backends._mosaic.lower_mosaic_or_reference``) each primitive lowers to one
Mosaic GPU kernel whose threads each own one complete sequential tree
traversal: one thread per world for the factor and one thread per
``(world, column)`` lane for substitutions and reductions. The tree iteration
is an on-device loop; no kernel or host round trip is issued per edge.
Admission is static: float32/float64 floating operands all of one dtype (mixed
precision always lowers the reference), one signed 32/64-bit index dtype,
at least one world, body, edge and column, at most
``_MAXIMUM_EDGES`` edges, ``_MAXIMUM_BODIES`` bodies and ``_MAXIMUM_COLUMNS``
columns per world, and every buffer within signed 32-bit element range. Any
other target, dtype or shape lowers the reference. Derivatives always
differentiate the reference; direct transposes of the linear substitution and
reduction transpose the reference.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from enum import IntEnum
from functools import partial
from numbers import Integral
from typing import NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax._src import dispatch
from jax._src.core import ShapedArray
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike

from ...backends._mosaic import lower_mosaic_or_reference


if TYPE_CHECKING:
    from jax.extend.mlir import ir


type Tangent = Array | ad.Zero
type Primal = Array | ad.UndefinedPrimal

# One warpgroup per CTA; one thread per independent sequential traversal.
_TILE = 128
# Warp width for coalesced AoSoA world-tiled GPU buffers: (W_tiles, ..., 32).
_WARP_SIZE = 32
# Static per-thread work and workspace bounds of the qualified native profile.
_MAXIMUM_EDGES = 1024
_MAXIMUM_BODIES = 4096
_MAXIMUM_COLUMNS = 256
_INT32_LIMIT = (1 << 31) - 1
_NATIVE_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_NATIVE_INDEX_DTYPES = (np.dtype(np.int32), np.dtype(np.int64))


def pack_aosoa_warp(
    array: ArrayLike,
    /,
    *,
    warp_size: int = _WARP_SIZE,
) -> Array:
    """Pack a leading-world array ``(W, *tail)`` into ``(W_tiles, *tail, warp_size)``.

    The leading world axis is zero-padded to a multiple of ``warp_size`` and
    transposed to the contiguous innermost axis so adjacent CUDA warp lanes
    execute coalesced unit-stride memory transactions.
    """

    if isinstance(warp_size, bool) or not isinstance(warp_size, Integral):
        raise TypeError("warp_size must be a positive integer.")
    width = int(warp_size)
    if width <= 0:
        raise ValueError("warp_size must be positive.")
    value = jnp.asarray(array)
    if value.ndim < 1:
        raise ValueError("pack_aosoa_warp requires an array with a leading world axis.")
    worlds = value.shape[0]
    tail = value.shape[1:]
    if worlds == 0:
        return jnp.zeros((0, *tail, width), dtype=value.dtype)
    tiles = (worlds + width - 1) // width
    padded_worlds = tiles * width
    if padded_worlds > worlds:
        pad_spec = ((0, padded_worlds - worlds),) + ((0, 0),) * (value.ndim - 1)
        value = jnp.pad(value, pad_spec)
    reshaped = value.reshape((tiles, width, *tail))
    perm = (0, *range(2, reshaped.ndim), 1)
    return jnp.transpose(reshaped, perm)


def unpack_aosoa_warp(
    packed: ArrayLike,
    worlds: int,
    /,
    *,
    warp_size: int = _WARP_SIZE,
) -> Array:
    """Unpack a warp-transposed AoSoA buffer ``(W_tiles, *tail, warp_size)`` to ``(W, *tail)``."""

    if isinstance(warp_size, bool) or not isinstance(warp_size, Integral):
        raise TypeError("warp_size must be a positive integer.")
    if isinstance(worlds, bool) or not isinstance(worlds, Integral):
        raise TypeError("worlds must be a non-negative integer.")
    width = int(warp_size)
    count = int(worlds)
    if width <= 0:
        raise ValueError("warp_size must be positive.")
    if count < 0:
        raise ValueError("worlds must be non-negative.")
    value = jnp.asarray(packed)
    if value.ndim < 2 or value.shape[-1] != width:
        raise ValueError(
            f"packed must have rank >= 2 and trailing extent {width}; got {value.shape}."
        )
    capacity = value.shape[0] * width
    if count > capacity:
        raise ValueError(f"worlds ({count}) exceeds packed AoSoA capacity ({capacity}).")
    tail = value.shape[1:-1]
    if count == 0:
        return jnp.zeros((0, *tail), dtype=value.dtype)
    perm = (0, value.ndim - 1, *range(1, value.ndim - 1))
    untransposed = jnp.transpose(value, perm)
    return untransposed.reshape((capacity, *tail))[:count]


class _Role(IntEnum):
    """Operand roles that declare world batching of the sweep primitives."""

    WORLD = 0
    INDEX = 1
    PLACEHOLDER = 2


# ---------------------------------------------------------------------------
# Canonical single-world references.
# ---------------------------------------------------------------------------


def _add_to_carry(carry: Array, index: Array, update: Array, /) -> Array:
    """Add in the promoted arithmetic dtype, then round into the carry dtype."""
    arithmetic_dtype = jnp.result_type(carry, update)
    return (
        carry.astype(arithmetic_dtype)
        .at[index]
        .add(update.astype(arithmetic_dtype))
        .astype(carry.dtype)
    )


def _factor_world(
    spatial_inertia: Array,
    transforms: Array,
    subspaces: Array,
    moving: Array,
    parents: Array,
    children: Array,
    /,
    diagonal_augmentation: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Reverse articulated-inertia recurrence of one world.

    The inertia carry keeps the spatial-inertia dtype and the edge results
    the transform (configuration) dtype; each step computes in the promoted
    type of its operands and rounds into its carry, as the original loop did.
    """

    edge_count = transforms.shape[0]
    dtype = transforms.dtype
    initial = (
        spatial_inertia,
        jnp.zeros((edge_count, 6), dtype=dtype),
        jnp.zeros((edge_count,), dtype=dtype),
        jnp.zeros((edge_count,), dtype=dtype),
        jnp.zeros((edge_count,), dtype=dtype),
    )
    if edge_count == 0:
        return initial

    type _FactorCarry = tuple[Array, Array, Array, Array, Array]

    def reverse_edge(index: Array, carry: _FactorCarry) -> _FactorCarry:
        inertia, projected, pivots, scales, reciprocal = carry
        edge = edge_count - 1 - index
        child_inertia = inertia[children[edge]]
        subspace = subspaces[edge]
        column = child_inertia @ subspace
        pivot = subspace @ column
        scale = jnp.abs(subspace) @ jnp.abs(child_inertia) @ jnp.abs(subspace)
        if diagonal_augmentation is not None:
            aug = jnp.where(
                moving[edge],
                diagonal_augmentation[edge],
                jnp.asarray(0.0, dtype=diagonal_augmentation.dtype),
            )
            pivot = pivot + aug
            scale = scale + jnp.abs(aug)
        invertible = moving[edge] & jnp.isfinite(pivot) & (pivot != 0.0)
        inverse = jnp.where(invertible, 1.0 / jnp.where(invertible, pivot, 1.0), 0.0)
        reduced = child_inertia - inverse * jnp.outer(column, column)
        inertia = _add_to_carry(
            inertia, parents[edge], transforms[edge].T @ reduced @ transforms[edge]
        )
        return (
            inertia,
            projected.at[edge].set(column.astype(projected.dtype)),
            pivots.at[edge].set(pivot.astype(pivots.dtype)),
            scales.at[edge].set(scale.astype(scales.dtype)),
            reciprocal.at[edge].set(inverse.astype(reciprocal.dtype)),
        )

    return jax.lax.fori_loop(0, edge_count, reverse_edge, initial)


def _solve_world(
    articulated: Array,
    transforms: Array,
    subspaces: Array,
    projected: Array,
    reciprocal: Array,
    parents: Array,
    children: Array,
    edge_effort: Array,
    body_bias: Array,
    edge_convective: Array,
    /,
    *,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[Array]:
    """Reverse then forward substitution of ``(E, K)`` columns of one world.

    ``articulated`` is read only with ``has_convective``; ``body_bias`` and
    ``edge_convective`` only with their flags. Scalar efforts, accelerations
    and results carry the dtype of ``articulated`` (or its placeholder); a
    supplied ``body_bias`` keeps its own carry dtype.
    """

    edge_count = transforms.shape[0]
    columns = edge_effort.shape[-1]
    dtype = articulated.dtype
    if edge_count == 0 or columns == 0:
        return (jnp.zeros((edge_count, columns), dtype=dtype),)
    bias = body_bias if has_bias else jnp.zeros((bodies, 6, columns), dtype=dtype)

    type _ReverseCarry = tuple[Array, Array]

    def reverse_edge(index: Array, carry: _ReverseCarry) -> _ReverseCarry:
        bias_, scalar_effort_ = carry
        edge = edge_count - 1 - index
        child_bias = bias_[children[edge]]
        effort = edge_effort[edge] - subspaces[edge] @ child_bias
        reduced_bias = (
            child_bias + projected[edge][:, None] * (reciprocal[edge] * effort)[None, :]
        )
        if has_convective:
            reduced_inertia = articulated[children[edge]] - reciprocal[edge] * jnp.outer(
                projected[edge], projected[edge]
            )
            reduced_bias = reduced_bias + reduced_inertia @ edge_convective[edge]
        bias_ = _add_to_carry(bias_, parents[edge], transforms[edge].T @ reduced_bias)
        return bias_, scalar_effort_.at[edge].set(effort.astype(scalar_effort_.dtype))

    _, scalar_effort = jax.lax.fori_loop(
        0,
        edge_count,
        reverse_edge,
        (bias, jnp.zeros((edge_count, columns), dtype=dtype)),
    )

    type _ForwardCarry = tuple[Array, Array]

    def forward_edge(edge: Array, carry: _ForwardCarry) -> _ForwardCarry:
        acceleration_, edge_acceleration_ = carry
        base = transforms[edge] @ acceleration_[parents[edge]]
        if has_convective:
            base = base + edge_convective[edge]
        rate = reciprocal[edge] * (scalar_effort[edge] - projected[edge] @ base)
        acceleration_ = acceleration_.at[children[edge]].set(
            (base + subspaces[edge][:, None] * rate[None, :]).astype(acceleration_.dtype)
        )
        return acceleration_, edge_acceleration_.at[edge].set(
            rate.astype(edge_acceleration_.dtype)
        )

    _, edge_acceleration = jax.lax.fori_loop(
        0,
        edge_count,
        forward_edge,
        (
            jnp.zeros((bodies, 6, columns), dtype=dtype),
            jnp.zeros((edge_count, columns), dtype=dtype),
        ),
    )
    return (edge_acceleration,)


def _reduce_world(
    transforms: Array,
    subspaces: Array,
    parents: Array,
    children: Array,
    body_force: Array,
    /,
) -> tuple[Array]:
    """Reverse force accumulation of ``(C, 6, K)`` columns of one world.

    The force carry keeps the ``body_force`` dtype. Each effort is computed in
    the promoted type of subspace and force and stored once, so a caller's
    final cast equals storing into its own carry dtype.
    """

    edge_count = transforms.shape[0]
    columns = body_force.shape[-1]
    effort_dtype = jnp.result_type(subspaces, body_force)
    if edge_count == 0 or columns == 0:
        return (jnp.zeros((edge_count, columns), dtype=effort_dtype),)

    type _ReduceCarry = tuple[Array, Array]

    def reverse_edge(index: Array, carry: _ReduceCarry) -> _ReduceCarry:
        force, effort = carry
        edge = edge_count - 1 - index
        child_force = force[children[edge]]
        effort = effort.at[edge].set(subspaces[edge] @ child_force)
        force = _add_to_carry(force, parents[edge], transforms[edge].T @ child_force)
        return force, effort

    _, edge_effort = jax.lax.fori_loop(
        0,
        edge_count,
        reverse_edge,
        (body_force, jnp.zeros((edge_count, columns), dtype=effort_dtype)),
    )
    return (edge_effort,)


# ---------------------------------------------------------------------------
# World-axis references bound by the primitives.
# ---------------------------------------------------------------------------


def _solve_roles(*, has_bias: bool, has_convective: bool) -> tuple[_Role, ...]:
    world, index, placeholder = _Role.WORLD, _Role.INDEX, _Role.PLACEHOLDER
    return (
        world if has_convective else placeholder,
        world,
        world,
        world,
        world,
        index,
        index,
        world,
        world if has_bias else placeholder,
        world if has_convective else placeholder,
    )


def _factor_roles(*, has_diagonal: bool) -> tuple[_Role, ...]:
    return (
        _Role.WORLD,
        _Role.WORLD,
        _Role.WORLD,
        _Role.WORLD,
        _Role.INDEX,
        _Role.INDEX,
        _Role.WORLD if has_diagonal else _Role.PLACEHOLDER,
    )


_REDUCE_ROLES = (_Role.WORLD, _Role.WORLD, _Role.INDEX, _Role.INDEX, _Role.WORLD)


def _has_world_axis(shape: Sequence[int], role: _Role, /) -> bool:
    """Numerical world operands and per-world ``(W, E)`` topology carry ``W``."""
    return role is _Role.WORLD or (role is _Role.INDEX and len(shape) == 2)


def _world_count(shapes: Sequence[Sequence[int]], roles: Sequence[_Role], /) -> int:
    """Common world count; a leading extent of one is shared by every world."""

    extents = set()
    for shape, role in zip(shapes, roles, strict=True):
        if not _has_world_axis(shape, role):
            continue
        if len(shape) == 0:
            raise ValueError(
                "Articulated sweep world operands need a leading world axis."
            )
        extents.add(shape[0])
    wide = extents - {1}
    if len(wide) > 1:
        raise ValueError(
            "Articulated sweep world extents must be one or a single common count."
        )
    return next(iter(wide)) if wide else 1


def _map_worlds(
    world_function: Callable[..., tuple[Array, ...]],
    roles: Sequence[_Role],
    operands: Sequence[Array],
    /,
) -> tuple[Array, ...]:
    """Apply one single-world reference over the leading world axis.

    Operands with a leading extent of one are shared logically by every world
    and are never copied per world.
    """

    worlds = _world_count([operand.shape for operand in operands], roles)
    world_axis = tuple(
        _has_world_axis(operand.shape, role)
        for operand, role in zip(operands, roles, strict=True)
    )
    if worlds == 1:
        # A single world evaluates the unmapped recurrence exactly.
        single = tuple(
            operand[0] if axis else operand
            for operand, axis in zip(operands, world_axis, strict=True)
        )
        return tuple(value[None] for value in world_function(*single))
    mapped = tuple(
        axis and operand.shape[0] == worlds
        for operand, axis in zip(operands, world_axis, strict=True)
    )
    arguments = tuple(
        operand[0] if axis and not mapping else operand
        for operand, axis, mapping in zip(operands, world_axis, mapped, strict=True)
    )
    in_axes = tuple(0 if mapping else None for mapping in mapped)
    return tuple(jax.vmap(world_function, in_axes=in_axes)(*arguments))


def _factor_world_with_diagonal(
    spatial_inertia: Array,
    transforms: Array,
    subspaces: Array,
    moving: Array,
    parents: Array,
    children: Array,
    diagonal_augmentation: Array,
    /,
    *,
    has_diagonal: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    return _factor_world(
        spatial_inertia,
        transforms,
        subspaces,
        moving,
        parents,
        children,
        diagonal_augmentation if has_diagonal else None,
    )


def _factor_reference(
    spatial_inertia: Array,
    transforms: Array,
    subspaces: Array,
    moving: Array,
    parents: Array,
    children: Array,
    diagonal_augmentation: Array,
    *,
    has_diagonal: bool,
) -> tuple[Array, ...]:
    """Canonical meaning of the factor primitive over its world axis."""

    return _map_worlds(
        partial(_factor_world_with_diagonal, has_diagonal=has_diagonal),
        _factor_roles(has_diagonal=has_diagonal),
        (
            spatial_inertia,
            transforms,
            subspaces,
            moving,
            parents,
            children,
            diagonal_augmentation,
        ),
    )


def _solve_reference(
    articulated: Array,
    transforms: Array,
    subspaces: Array,
    projected: Array,
    reciprocal: Array,
    parents: Array,
    children: Array,
    edge_effort: Array,
    body_bias: Array,
    edge_convective: Array,
    *,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[Array, ...]:
    """Canonical meaning of the substitution primitive over its world axis."""

    return _map_worlds(
        partial(
            _solve_world, bodies=bodies, has_bias=has_bias, has_convective=has_convective
        ),
        _solve_roles(has_bias=has_bias, has_convective=has_convective),
        (
            articulated,
            transforms,
            subspaces,
            projected,
            reciprocal,
            parents,
            children,
            edge_effort,
            body_bias,
            edge_convective,
        ),
    )


def _forces_reference(
    transforms: Array,
    subspaces: Array,
    parents: Array,
    children: Array,
    body_force: Array,
) -> tuple[Array, ...]:
    """Canonical meaning of the force-reduction primitive over its world axis."""

    return _map_worlds(
        _reduce_world,
        _REDUCE_ROLES,
        (transforms, subspaces, parents, children, body_force),
    )


# ---------------------------------------------------------------------------
# Abstract evaluation.
# ---------------------------------------------------------------------------


def _require_real(value: ShapedArray, name: str, /) -> None:
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise TypeError(f"Articulated sweep {name} must be a real floating array.")


def _require(
    value: ShapedArray, worlds: int, tail: tuple[int, ...], name: str, /
) -> None:
    """Real floating operand of shape ``(1 or W,) + tail``; dtypes may differ."""
    _require_real(value, name)
    if (
        value.ndim != 1 + len(tail)
        or value.shape[0] not in (1, worlds)
        or value.shape[1:] != tail
    ):
        raise ValueError(
            f"Articulated sweep {name} must have shape (1 or {worlds},) + {tail}; "
            f"got {value.shape}."
        )


def _require_placeholder(value: ShapedArray, name: str, /) -> None:
    _require_real(value, name)
    if value.shape != ():
        raise ValueError(f"Absent articulated sweep {name} must be a scalar placeholder.")


def _require_indices(
    parents: ShapedArray, children: ShapedArray, worlds: int, edges: int, /
) -> None:
    for value, name in ((parents, "parents"), (children, "children")):
        if not jnp.issubdtype(value.dtype, jnp.integer):
            raise TypeError(f"Articulated sweep {name} must be an integer array.")
        if value.shape not in ((edges,), (1, edges), (worlds, edges)):
            raise ValueError(
                f"Articulated sweep {name} must have shape {(edges,)} or "
                f"(1 or {worlds}, {edges}); got {value.shape}."
            )


def _abstract_worlds(operands: Sequence[ShapedArray], roles: Sequence[_Role], /) -> int:
    return _world_count([value.shape for value in operands], roles)


def _reference_avals(
    reference: Callable[..., tuple[Array, ...]],
    operands: Sequence[ShapedArray],
    /,
    **params: int | bool,
) -> tuple[ShapedArray, ...]:
    """Result types are those of the canonical reference, including promotion."""

    specs = tuple(
        jax.ShapeDtypeStruct(value.shape, value.dtype, weak_type=value.weak_type)
        for value in operands
    )
    result = jax.eval_shape(partial(reference, **params), *specs)
    return tuple(
        ShapedArray(value.shape, value.dtype, weak_type=value.weak_type)
        for value in result
    )


def _factor_abstract(
    spatial_inertia: ShapedArray,
    transforms: ShapedArray,
    subspaces: ShapedArray,
    moving: ShapedArray,
    parents: ShapedArray,
    children: ShapedArray,
    diagonal_augmentation: ShapedArray,
    *,
    has_diagonal: bool,
) -> tuple[ShapedArray, ...]:
    operands = (
        spatial_inertia,
        transforms,
        subspaces,
        moving,
        parents,
        children,
        diagonal_augmentation,
    )
    _require_real(spatial_inertia, "spatial inertia")
    if spatial_inertia.ndim != 4 or spatial_inertia.shape[2:] != (6, 6):
        raise ValueError("Articulated sweep spatial inertia must be (world, body, 6, 6).")
    if transforms.ndim != 4:
        raise ValueError("Articulated sweep transforms must be (world, edge, 6, 6).")
    worlds = _abstract_worlds(operands, _factor_roles(has_diagonal=has_diagonal))
    bodies = spatial_inertia.shape[1]
    edges = transforms.shape[1]
    _require(spatial_inertia, worlds, (bodies, 6, 6), "spatial inertia")
    _require(transforms, worlds, (edges, 6, 6), "transforms")
    _require(subspaces, worlds, (edges, 6), "subspaces")
    if (
        moving.ndim != 2
        or moving.shape[0] not in (1, worlds)
        or moving.shape[1] != edges
        or moving.dtype != jnp.bool_
    ):
        raise TypeError(
            "Articulated sweep moving mask must be a (1 or world, edge) bool array."
        )
    _require_indices(parents, children, worlds, edges)
    if has_diagonal:
        _require(diagonal_augmentation, worlds, (edges,), "diagonal augmentation")
    else:
        _require_placeholder(diagonal_augmentation, "diagonal augmentation")
    return _reference_avals(_factor_reference, operands, has_diagonal=has_diagonal)


def _solve_abstract(
    articulated: ShapedArray,
    transforms: ShapedArray,
    subspaces: ShapedArray,
    projected: ShapedArray,
    reciprocal: ShapedArray,
    parents: ShapedArray,
    children: ShapedArray,
    edge_effort: ShapedArray,
    body_bias: ShapedArray,
    edge_convective: ShapedArray,
    *,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[ShapedArray, ...]:
    operands = (
        articulated,
        transforms,
        subspaces,
        projected,
        reciprocal,
        parents,
        children,
        edge_effort,
        body_bias,
        edge_convective,
    )
    _require_real(transforms, "transforms")
    if transforms.ndim != 4 or transforms.shape[2:] != (6, 6):
        raise ValueError("Articulated sweep transforms must be (world, edge, 6, 6).")
    if type(bodies) is not int or bodies < 0:
        raise ValueError(
            "Articulated sweep body capacity must be a non-negative integer."
        )
    if edge_effort.ndim != 3:
        raise ValueError("Articulated sweep edge effort must be (world, edge, column).")
    worlds = _abstract_worlds(
        operands, _solve_roles(has_bias=has_bias, has_convective=has_convective)
    )
    edges = transforms.shape[1]
    columns = edge_effort.shape[2]
    _require(transforms, worlds, (edges, 6, 6), "transforms")
    _require(subspaces, worlds, (edges, 6), "subspaces")
    _require(projected, worlds, (edges, 6), "projected columns")
    _require(reciprocal, worlds, (edges,), "reciprocal pivots")
    _require(edge_effort, worlds, (edges, columns), "edge effort")
    _require_indices(parents, children, worlds, edges)
    if has_convective:
        _require(articulated, worlds, (bodies, 6, 6), "articulated inertia")
        _require(edge_convective, worlds, (edges, 6, columns), "edge convective")
    else:
        _require_placeholder(articulated, "articulated inertia")
        _require_placeholder(edge_convective, "edge convective")
    if has_bias:
        _require(body_bias, worlds, (bodies, 6, columns), "body bias")
    else:
        _require_placeholder(body_bias, "body bias")
    return _reference_avals(
        _solve_reference,
        operands,
        bodies=bodies,
        has_bias=has_bias,
        has_convective=has_convective,
    )


def _reduce_abstract(
    transforms: ShapedArray,
    subspaces: ShapedArray,
    parents: ShapedArray,
    children: ShapedArray,
    body_force: ShapedArray,
) -> tuple[ShapedArray, ...]:
    operands = (transforms, subspaces, parents, children, body_force)
    _require_real(body_force, "body force")
    if body_force.ndim != 4 or body_force.shape[2] != 6:
        raise ValueError("Articulated sweep body force must be (world, body, 6, column).")
    if transforms.ndim != 4:
        raise ValueError("Articulated sweep transforms must be (world, edge, 6, 6).")
    worlds = _abstract_worlds(operands, _REDUCE_ROLES)
    edges = transforms.shape[1]
    _require(body_force, worlds, body_force.shape[1:], "body force")
    _require(transforms, worlds, (edges, 6, 6), "transforms")
    _require(subspaces, worlds, (edges, 6), "subspaces")
    _require_indices(parents, children, worlds, edges)
    return _reference_avals(_forces_reference, operands)


# ---------------------------------------------------------------------------
# Native Mosaic GPU kernels.
# ---------------------------------------------------------------------------


def _admitted(
    *,
    floating: Sequence[Array],
    indices: Sequence[Array],
    worlds: int,
    bodies: int,
    edges: int,
    lanes: int,
    columns: int,
    buffers: Sequence[int],
) -> bool:
    """Static native profile; anything else lowers the canonical reference.

    Every floating operand must share one float32/float64 dtype: mixed
    precision keeps the reference's per-carry promotion and rounding.
    """

    floating_dtypes = {np.dtype(value.dtype) for value in floating}
    index_dtypes = {np.dtype(value.dtype) for value in indices}
    return (
        len(floating_dtypes) == 1
        and next(iter(floating_dtypes)) in _NATIVE_DTYPES
        and len(index_dtypes) == 1
        and next(iter(index_dtypes)) in _NATIVE_INDEX_DTYPES
        and worlds >= 1
        and 1 <= bodies <= _MAXIMUM_BODIES
        and 1 <= edges <= _MAXIMUM_EDGES
        and 1 <= columns <= _MAXIMUM_COLUMNS
        # Lane ids are 32-bit; buffers stay within signed 32-bit element range.
        and lanes <= _INT32_LIMIT - _TILE
        and all(size <= _INT32_LIMIT for size in buffers)
    )


class _Emitter:
    """Scalar SSA helpers for one lane of a sequential tree traversal."""

    def __init__(self, dtype: np.dtype, index_dtype: np.dtype, /) -> None:
        from jax.experimental.mosaic import gpu as mgpu
        from jax.extend.mlir import ir
        from jax.extend.mlir.dialects import arith, math as mlir_math, memref

        self._mgpu = mgpu
        self._arith = arith
        self._memref = memref
        self._math = mlir_math
        self.index = ir.IndexType.get()
        self.i1 = ir.IntegerType.get_signless(1)
        self.integer = ir.IntegerType.get_signless(8 * index_dtype.itemsize)
        self.real = (
            ir.F32Type.get() if dtype == np.dtype(np.float32) else ir.F64Type.get()
        )
        self.zero = mgpu.c(0.0, self.real)
        self.one = mgpu.c(1.0, self.real)
        self.infinity = mgpu.c(math.inf, self.real)

    def constant(self, value: int, /) -> ir.Value:
        return self._mgpu.c(value, self.index)

    def _indices(self, indices: Sequence[ir.Value | int], /) -> list[ir.Value]:
        return [
            self.constant(value) if isinstance(value, int) else value for value in indices
        ]

    def load(self, ref: ir.Value, *indices: ir.Value | int) -> ir.Value:
        return self._memref.load(ref, self._indices(indices))

    def store(self, value: ir.Value, ref: ir.Value, *indices: ir.Value | int) -> None:
        self._memref.store(value, ref, self._indices(indices))

    def add(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.addf(left, right)

    def sub(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.subf(left, right)

    def mul(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.mulf(left, right)

    def div(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.divf(left, right)

    def abs(self, value: ir.Value, /) -> ir.Value:
        return self._math.absf(value)

    def sqrt(self, value: ir.Value, /) -> ir.Value:
        return self._math.sqrt(value)

    def neg(self, value: ir.Value, /) -> ir.Value:
        return self._arith.negf(value)

    def gt(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.cmpf(self._arith.CmpFPredicate.OGT, left, right)

    def lt(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.cmpf(self._arith.CmpFPredicate.OLT, left, right)

    def int_lt(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.cmpi(self._arith.CmpIPredicate.slt, left, right)

    def int_eq(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.cmpi(self._arith.CmpIPredicate.eq, left, right)

    def dot(self, left: Sequence[ir.Value], right: Sequence[ir.Value], /) -> ir.Value:
        """Sequential contraction in ascending component order."""
        total = self.mul(left[0], right[0])
        for first, second in zip(left[1:], right[1:], strict=True):
            total = self.add(total, self.mul(first, second))
        return total

    def select(self, condition: ir.Value, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.select(condition, left, right)

    def both(self, left: ir.Value, right: ir.Value, /) -> ir.Value:
        return self._arith.andi(left, right)

    def finite(self, value: ir.Value, /) -> ir.Value:
        # Ordered comparison: NaN and infinities are both rejected.
        return self._arith.cmpf(
            self._arith.CmpFPredicate.OLT, self.abs(value), self.infinity
        )

    def nonzero(self, value: ir.Value, /) -> ir.Value:
        return self._arith.cmpf(self._arith.CmpFPredicate.UNE, value, self.zero)

    def reversed_edge(self, step: ir.Value, edges: int, /) -> ir.Value:
        return self._arith.subi(self.constant(edges - 1), step)

    def split(self, lane: ir.Value, columns: int, /) -> tuple[ir.Value, ir.Value]:
        width = self.constant(columns)
        return self._arith.divui(lane, width), self._arith.remui(lane, width)

    def loop(self, count: int, /) -> Callable[[Callable[[ir.Value], None]], None]:
        """Emit one device-side ``scf.for`` over ``range(count)``."""

        def decorate(body: Callable[[ir.Value], None]) -> None:
            @self._mgpu.fori(self.constant(count), [])
            def _(position: ir.Value, carry: list[ir.Value]) -> list[ir.Value]:
                del carry
                body(position)
                return []

        return decorate

    def when(self, condition: ir.Value, /) -> AbstractContextManager[None]:
        return self._mgpu.when(condition)

    def _normalized(self, raw: ir.Value, size: int, /) -> ir.Value:
        """``jnp`` scalar-index normalization: one wrap of a negative index."""
        zero = self._mgpu.c(0, self.integer)
        negative = self._arith.cmpi(self._arith.CmpIPredicate.slt, raw, zero)
        return self.select(
            negative, self._arith.addi(raw, self._mgpu.c(size, self.integer)), raw
        )

    def gather_index(self, raw: ir.Value, size: int, /) -> ir.Value:
        """Normalize once, then clamp into ``[0, size)`` as ``dynamic_slice``."""
        normalized = self._normalized(raw, size)
        bounded = self._arith.minsi(
            self._arith.maxsi(normalized, self._mgpu.c(0, self.integer)),
            self._mgpu.c(size - 1, self.integer),
        )
        return self._arith.index_cast(self.index, bounded)

    def scatter_index(self, raw: ir.Value, size: int, /) -> tuple[ir.Value, ir.Value]:
        """Normalize once; out-of-range updates are dropped as ``.at[]`` does."""
        normalized = self._normalized(raw, size)
        zero = self._mgpu.c(0, self.integer)
        predicate = self._arith.CmpIPredicate
        inside = self.both(
            self._arith.cmpi(predicate.sge, normalized, zero),
            self._arith.cmpi(predicate.slt, normalized, self._mgpu.c(size, self.integer)),
        )
        safe = self.select(inside, normalized, zero)
        return self._arith.index_cast(self.index, safe), inside


def _launch(
    body: Callable[[_Emitter, ir.Value, tuple[ir.Value, ...]], None],
    operands: Sequence[Array],
    out_type: tuple[jax.ShapeDtypeStruct, ...],
    *,
    dtype: np.dtype,
    index_dtype: np.dtype,
    lanes: int,
    flops: int,
    bytes_accessed: int,
) -> tuple[Array, ...]:
    """One Mosaic GPU kernel; each thread runs ``body`` for its own lane."""

    from jax.experimental import pallas as pl
    from jax.experimental.mosaic import gpu as mgpu
    from jax.experimental.pallas import mosaic_gpu as plgpu
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith, vector

    tiles = -(-lanes // _TILE)
    layout = plgpu.Layout.WG_STRIDED((_TILE,), vec_size=1)

    @plgpu.inline_mgpu(
        arg_types=(layout,) + (plgpu.RefType(),) * (len(operands) + len(out_type))
    )
    def traverse(_: object, lane_array: mgpu.FragmentedArray, *refs: ir.Value) -> None:
        i32 = ir.IntegerType.get_signless(32)
        # WG_STRIDED with vec_size=1 gives each of the 128 threads one lane.
        (register,) = lane_array.registers.flat
        lane = vector.extract(register, [], [0])
        # Tail lanes issue no loads and no stores.
        with mgpu.when(arith.cmpi(arith.CmpIPredicate.slt, lane, mgpu.c(lanes, i32))):
            emitter = _Emitter(dtype, index_dtype)
            body(emitter, arith.index_cast(emitter.index, lane), tuple(refs))

    def kernel(*refs: jax.Ref) -> None:
        start = jax.lax.axis_index("lanes") * _TILE
        ids = start + plgpu.broadcasted_iota(jnp.int32, (_TILE,), 0, layout=layout)
        traverse(plgpu.layout_cast(ids, layout), *refs)

    result = plgpu.kernel(
        kernel,
        out_type=out_type,
        grid=(tiles,),
        grid_names=("lanes",),
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Lane
        ),
        cost_estimate=pl.CostEstimate(
            flops=flops, transcendentals=0, bytes_accessed=bytes_accessed
        ),
    )(*operands)
    return tuple(result)


def _pack_world_aosoa(operand: Array, spans: bool, /) -> Array:
    """Pack a world-spanning operand to AoSoA ``(W_tiles, *tail, 32)``, or unwrap shared world 0."""
    return pack_aosoa_warp(operand) if spans else operand[0]


def _aosoa_load(
    emit: _Emitter,
    ref: ir.Value,
    spans: bool,
    tile: ir.Value,
    warp_lane: ir.Value,
    *indices: ir.Value | int,
) -> ir.Value:
    if spans:
        return emit.load(ref, tile, *indices, warp_lane)
    return emit.load(ref, *indices)


def _launch_aosoa(
    body: Callable[[_Emitter, ir.Value, ir.Value, ir.Value, tuple[ir.Value, ...]], None],
    operands: Sequence[Array],
    out_type: tuple[jax.ShapeDtypeStruct, ...],
    *,
    dtype: np.dtype,
    index_dtype: np.dtype,
    worlds: int,
    columns: int,
    flops: int,
    bytes_accessed: int,
) -> tuple[Array, ...]:
    """One Mosaic GPU kernel over 32-wide AoSoA warp-transposed world tiles.

    Threads are ordered ``(column, tile, warp_lane)`` so every hardware warp of
    32 lanes shares ``(column, tile)`` and accesses contiguous innermost words
    ``(..., warp_lane)`` for unit-stride coalesced transactions.
    """

    from jax.experimental import pallas as pl
    from jax.experimental.mosaic import gpu as mgpu
    from jax.experimental.pallas import mosaic_gpu as plgpu
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import arith, vector

    world_tiles = (worlds + _WARP_SIZE - 1) // _WARP_SIZE
    padded_worlds = world_tiles * _WARP_SIZE
    total_lanes = columns * padded_worlds
    grid_tiles = -(-total_lanes // _TILE)
    layout = plgpu.Layout.WG_STRIDED((_TILE,), vec_size=1)

    @plgpu.inline_mgpu(
        arg_types=(layout,) + (plgpu.RefType(),) * (len(operands) + len(out_type))
    )
    def traverse(_: object, lane_array: mgpu.FragmentedArray, *refs: ir.Value) -> None:
        i32 = ir.IntegerType.get_signless(32)
        (register,) = lane_array.registers.flat
        lane = vector.extract(register, [], [0])
        with mgpu.when(
            arith.cmpi(arith.CmpIPredicate.slt, lane, mgpu.c(total_lanes, i32))
        ):
            padded_c = mgpu.c(padded_worlds, i32)
            warp_c = mgpu.c(_WARP_SIZE, i32)
            col_i32 = arith.divui(lane, padded_c)
            world_i32 = arith.remui(lane, padded_c)
            with mgpu.when(
                arith.cmpi(arith.CmpIPredicate.slt, world_i32, mgpu.c(worlds, i32))
            ):
                tile_i32 = arith.divui(world_i32, warp_c)
                warp_lane_i32 = arith.remui(world_i32, warp_c)
                emitter = _Emitter(dtype, index_dtype)
                body(
                    emitter,
                    arith.index_cast(emitter.index, tile_i32),
                    arith.index_cast(emitter.index, warp_lane_i32),
                    arith.index_cast(emitter.index, col_i32),
                    tuple(refs),
                )

    def kernel(*refs: jax.Ref) -> None:
        start = jax.lax.axis_index("lanes") * _TILE
        ids = start + plgpu.broadcasted_iota(jnp.int32, (_TILE,), 0, layout=layout)
        traverse(plgpu.layout_cast(ids, layout), *refs)

    result = plgpu.kernel(
        kernel,
        out_type=out_type,
        grid=(grid_tiles,),
        grid_names=("lanes",),
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Lane
        ),
        cost_estimate=pl.CostEstimate(
            flops=flops, transcendentals=0, bytes_accessed=bytes_accessed
        ),
    )(*operands)
    return tuple(result)


def _matrix(
    emit: _Emitter, ref: ir.Value, *prefix: ir.Value | int
) -> list[list[ir.Value]]:
    return [
        [emit.load(ref, *prefix, row, column) for column in range(6)] for row in range(6)
    ]


def _vector(emit: _Emitter, ref: ir.Value, *prefix: ir.Value | int) -> list[ir.Value]:
    return [emit.load(ref, *prefix, component) for component in range(6)]


def _column(
    emit: _Emitter, ref: ir.Value, *prefix: ir.Value | int, column: ir.Value
) -> list[ir.Value]:
    return [emit.load(ref, *prefix, component, column) for component in range(6)]


def _transposed_action(
    emit: _Emitter, transform: list[list[ir.Value]], value: Sequence[ir.Value], /
) -> list[ir.Value]:
    """``Xᵀ v`` with ascending contraction order."""
    return [
        emit.dot([transform[row][column] for row in range(6)], value)
        for column in range(6)
    ]


def _index(
    emit: _Emitter, ref: ir.Value, world: ir.Value, edge: ir.Value, shared: bool, /
) -> ir.Value:
    return emit.load(ref, edge) if shared else emit.load(ref, world, edge)


def _spans_worlds(
    operands: Sequence[Array], roles: Sequence[_Role], worlds: int, /
) -> tuple[bool, ...]:
    """Whether each operand has a full world axis rather than a shared one.

    Operands without a world axis, and world-axis operands of leading extent
    one, are read at world zero by every lane.
    """
    return tuple(
        _has_world_axis(operand.shape, role) and operand.shape[0] == worlds
        for operand, role in zip(operands, roles, strict=True)
    )


def _world_reader(
    emit: _Emitter, world: ir.Value, spans: Sequence[bool], /
) -> Callable[[int], ir.Value]:
    """World coordinate of operand ``position`` for this lane."""
    origin = emit.constant(0)

    def at(position: int) -> ir.Value:
        return world if spans[position] else origin

    return at


def _factor_native(
    spatial_inertia: Array,
    transforms: Array,
    subspaces: Array,
    moving: Array,
    parents: Array,
    children: Array,
    diagonal_augmentation: Array,
    *,
    has_diagonal: bool,
) -> tuple[Array, ...]:
    operands = (
        spatial_inertia,
        transforms,
        subspaces,
        moving,
        parents,
        children,
        diagonal_augmentation,
    )
    roles = _factor_roles(has_diagonal=has_diagonal)
    worlds = _world_count([operand.shape for operand in operands], roles)
    bodies = spatial_inertia.shape[1]
    edges = transforms.shape[1]
    dtype = np.dtype(spatial_inertia.dtype)
    floating = (
        (spatial_inertia, transforms, subspaces, diagonal_augmentation)
        if has_diagonal
        else (spatial_inertia, transforms, subspaces)
    )
    if not _admitted(
        floating=floating,
        indices=(parents, children),
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=worlds,
        columns=1,
        buffers=(worlds * bodies * 36, worlds * edges * 36),
    ):
        return _factor_reference(*operands, has_diagonal=has_diagonal)
    spans = _spans_worlds(operands, roles, worlds)
    parents_shared = parents.ndim == 1
    children_shared = children.ndim == 1
    kernel_operands = operands if has_diagonal else operands[:6]

    def body(emit: _Emitter, world: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        at = _world_reader(emit, world, spans)
        iterator = iter(refs)
        spatial_ref = next(iterator)
        transform_ref = next(iterator)
        subspace_ref = next(iterator)
        moving_ref = next(iterator)
        parent_ref = next(iterator)
        child_ref = next(iterator)
        diag_ref = next(iterator) if has_diagonal else None
        articulated_ref = next(iterator)
        projected_ref = next(iterator)
        pivot_ref = next(iterator)
        scale_ref = next(iterator)
        reciprocal_ref = next(iterator)

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            for row in range(6):
                for column in range(6):
                    emit.store(
                        emit.load(spatial_ref, at(0), body_index, row, column),
                        articulated_ref,
                        world,
                        body_index,
                        row,
                        column,
                    )

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            edge = emit.reversed_edge(step, edges)
            child = emit.gather_index(
                _index(emit, child_ref, at(5), edge, children_shared), bodies
            )
            inertia = _matrix(emit, articulated_ref, world, child)
            subspace = _vector(emit, subspace_ref, at(2), edge)
            column = [emit.dot(inertia[row], subspace) for row in range(6)]
            pivot = emit.dot(subspace, column)
            absolute = [emit.abs(value) for value in subspace]
            weighted = [
                emit.dot(absolute, [emit.abs(inertia[row][index]) for row in range(6)])
                for index in range(6)
            ]
            scale = emit.dot(weighted, absolute)
            is_moving = emit.load(moving_ref, at(3), edge)
            if diag_ref is not None:
                aug = emit.select(is_moving, emit.load(diag_ref, at(6), edge), emit.zero)
                pivot = emit.add(pivot, aug)
                scale = emit.add(scale, emit.abs(aug))
            invertible = emit.both(
                emit.both(is_moving, emit.finite(pivot)),
                emit.nonzero(pivot),
            )
            inverse = emit.select(
                invertible,
                emit.div(emit.one, emit.select(invertible, pivot, emit.one)),
                emit.zero,
            )
            reduced = [
                [
                    emit.sub(
                        inertia[row][index],
                        emit.mul(inverse, emit.mul(column[row], column[index])),
                    )
                    for index in range(6)
                ]
                for row in range(6)
            ]
            transform = _matrix(emit, transform_ref, at(1), edge)
            # (Xᵀ R) X in the grouping of the reference expression.
            left = [
                [
                    emit.dot(
                        [transform[inner][row] for inner in range(6)],
                        [reduced[inner][index] for inner in range(6)],
                    )
                    for index in range(6)
                ]
                for row in range(6)
            ]
            update = [
                [
                    emit.dot(left[row], [transform[inner][index] for inner in range(6)])
                    for index in range(6)
                ]
                for row in range(6)
            ]
            for row in range(6):
                emit.store(column[row], projected_ref, world, edge, row)
            emit.store(pivot, pivot_ref, world, edge)
            emit.store(scale, scale_ref, world, edge)
            emit.store(inverse, reciprocal_ref, world, edge)
            parent, inside = emit.scatter_index(
                _index(emit, parent_ref, at(4), edge, parents_shared), bodies
            )
            with emit.when(inside):
                for row in range(6):
                    for index in range(6):
                        emit.store(
                            emit.add(
                                emit.load(articulated_ref, world, parent, row, index),
                                update[row][index],
                            ),
                            articulated_ref,
                            world,
                            parent,
                            row,
                            index,
                        )

    itemsize = dtype.itemsize
    out_type = (
        jax.ShapeDtypeStruct((worlds, bodies, 6, 6), dtype),
        jax.ShapeDtypeStruct((worlds, edges, 6), dtype),
        jax.ShapeDtypeStruct((worlds, edges), dtype),
        jax.ShapeDtypeStruct((worlds, edges), dtype),
        jax.ShapeDtypeStruct((worlds, edges), dtype),
    )
    return _launch(
        body,
        kernel_operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(parents.dtype),
        lanes=worlds,
        flops=worlds * edges * 1100,
        bytes_accessed=worlds
        * (
            itemsize
            * (2 * 36 * bodies + edges * (36 + 6 + 36 * 3 + 9 + int(has_diagonal)))
            + edges * 17
        ),
    )


def _solve_native(
    articulated: Array,
    transforms: Array,
    subspaces: Array,
    projected: Array,
    reciprocal: Array,
    parents: Array,
    children: Array,
    edge_effort: Array,
    body_bias: Array,
    edge_convective: Array,
    *,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[Array, ...]:
    operands = (
        articulated,
        transforms,
        subspaces,
        projected,
        reciprocal,
        parents,
        children,
        edge_effort,
        body_bias,
        edge_convective,
    )
    roles = _solve_roles(has_bias=has_bias, has_convective=has_convective)
    worlds = _world_count([operand.shape for operand in operands], roles)
    edges = transforms.shape[1]
    columns = edge_effort.shape[2]
    dtype = np.dtype(edge_effort.dtype)
    if not _admitted(
        floating=(
            articulated,
            transforms,
            subspaces,
            projected,
            reciprocal,
            edge_effort,
            body_bias,
            edge_convective,
        ),
        indices=(parents, children),
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=worlds * columns,
        columns=columns,
        buffers=(
            worlds * bodies * 36,
            worlds * edges * 36,
            worlds * bodies * 6 * columns,
            worlds * edges * 6 * columns,
        ),
    ):
        return _solve_reference(
            *operands, bodies=bodies, has_bias=has_bias, has_convective=has_convective
        )
    spans = _spans_worlds(operands, roles, worlds)
    parents_shared = parents.ndim == 1
    children_shared = children.ndim == 1
    kernel_operands = (
        ((articulated,) if has_convective else ())
        + (transforms, subspaces, projected, reciprocal, parents, children, edge_effort)
        + ((body_bias,) if has_bias else ())
        + ((edge_convective,) if has_convective else ())
    )

    def body(emit: _Emitter, lane: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        iterator = iter(refs)
        articulated_ref = next(iterator) if has_convective else None
        transform_ref = next(iterator)
        subspace_ref = next(iterator)
        projected_ref = next(iterator)
        reciprocal_ref = next(iterator)
        parent_ref = next(iterator)
        child_ref = next(iterator)
        effort_ref = next(iterator)
        bias_ref = next(iterator) if has_bias else None
        convective_ref = next(iterator) if has_convective else None
        output_ref = next(iterator)
        workspace_ref = next(iterator)
        world, column = emit.split(lane, columns)
        at = _world_reader(emit, world, spans)

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            for component in range(6):
                emit.store(
                    emit.zero
                    if bias_ref is None
                    else emit.load(bias_ref, at(8), body_index, component, column),
                    workspace_ref,
                    world,
                    body_index,
                    component,
                    column,
                )

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            edge = emit.reversed_edge(step, edges)
            child = emit.gather_index(
                _index(emit, child_ref, at(6), edge, children_shared), bodies
            )
            child_bias = _column(emit, workspace_ref, world, child, column=column)
            subspace = _vector(emit, subspace_ref, at(2), edge)
            projection = _vector(emit, projected_ref, at(3), edge)
            inverse = emit.load(reciprocal_ref, at(4), edge)
            effort = emit.sub(
                emit.load(effort_ref, at(7), edge, column),
                emit.dot(subspace, child_bias),
            )
            scaled = emit.mul(inverse, effort)
            reduced = [
                emit.add(child_bias[row], emit.mul(projection[row], scaled))
                for row in range(6)
            ]
            if articulated_ref is not None and convective_ref is not None:
                inertia = _matrix(emit, articulated_ref, at(0), child)
                convective = _column(emit, convective_ref, at(9), edge, column=column)
                reduced = [
                    emit.add(
                        reduced[row],
                        emit.dot(
                            [
                                emit.sub(
                                    inertia[row][index],
                                    emit.mul(
                                        inverse,
                                        emit.mul(projection[row], projection[index]),
                                    ),
                                )
                                for index in range(6)
                            ],
                            convective,
                        ),
                    )
                    for row in range(6)
                ]
            update = _transposed_action(
                emit, _matrix(emit, transform_ref, at(1), edge), reduced
            )
            emit.store(effort, output_ref, world, edge, column)
            parent, inside = emit.scatter_index(
                _index(emit, parent_ref, at(5), edge, parents_shared), bodies
            )
            with emit.when(inside):
                for component in range(6):
                    emit.store(
                        emit.add(
                            emit.load(workspace_ref, world, parent, component, column),
                            update[component],
                        ),
                        workspace_ref,
                        world,
                        parent,
                        component,
                        column,
                    )

        # The reverse bias is dead; the workspace now carries accelerations.
        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            for component in range(6):
                emit.store(emit.zero, workspace_ref, world, body_index, component, column)

        @emit.loop(edges)
        def _(edge: ir.Value) -> None:
            parent = emit.gather_index(
                _index(emit, parent_ref, at(5), edge, parents_shared), bodies
            )
            acceleration = _column(emit, workspace_ref, world, parent, column=column)
            transform = _matrix(emit, transform_ref, at(1), edge)
            base = [emit.dot(transform[row], acceleration) for row in range(6)]
            if convective_ref is not None:
                base = [
                    emit.add(
                        base[row], emit.load(convective_ref, at(9), edge, row, column)
                    )
                    for row in range(6)
                ]
            rate = emit.mul(
                emit.load(reciprocal_ref, at(4), edge),
                emit.sub(
                    emit.load(output_ref, world, edge, column),
                    emit.dot(_vector(emit, projected_ref, at(3), edge), base),
                ),
            )
            subspace = _vector(emit, subspace_ref, at(2), edge)
            child, inside = emit.scatter_index(
                _index(emit, child_ref, at(6), edge, children_shared), bodies
            )
            with emit.when(inside):
                for component in range(6):
                    emit.store(
                        emit.add(base[component], emit.mul(subspace[component], rate)),
                        workspace_ref,
                        world,
                        child,
                        component,
                        column,
                    )
            emit.store(rate, output_ref, world, edge, column)

    itemsize = dtype.itemsize
    lanes = worlds * columns
    out_type = (
        jax.ShapeDtypeStruct((worlds, edges, columns), dtype),
        jax.ShapeDtypeStruct((worlds, bodies, 6, columns), dtype),
    )
    convective_terms = int(has_convective)
    edge_bytes = (
        itemsize * (2 * 36 + 4 * 6 + 2 + 3 + (36 + 12) * convective_terms) + 2 * 8
    )
    (acceleration, _) = _launch(
        body,
        kernel_operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(parents.dtype),
        lanes=lanes,
        flops=lanes * edges * (150 + 170 * convective_terms),
        bytes_accessed=lanes
        * (edges * edge_bytes + bodies * itemsize * 6 * (3 + int(has_bias))),
    )
    return (acceleration,)


def _reduce_native(
    transforms: Array,
    subspaces: Array,
    parents: Array,
    children: Array,
    body_force: Array,
) -> tuple[Array, ...]:
    operands = (transforms, subspaces, parents, children, body_force)
    worlds = _world_count([operand.shape for operand in operands], _REDUCE_ROLES)
    _, bodies, _, columns = body_force.shape
    edges = transforms.shape[1]
    dtype = np.dtype(body_force.dtype)
    if not _admitted(
        floating=(transforms, subspaces, body_force),
        indices=(parents, children),
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=worlds * columns,
        columns=columns,
        buffers=(worlds * edges * 36, worlds * bodies * 6 * columns),
    ):
        return _forces_reference(*operands)
    spans = _spans_worlds(operands, _REDUCE_ROLES, worlds)
    parents_shared = parents.ndim == 1
    children_shared = children.ndim == 1

    def body(emit: _Emitter, lane: ir.Value, refs: tuple[ir.Value, ...]) -> None:
        (
            transform_ref,
            subspace_ref,
            parent_ref,
            child_ref,
            force_ref,
            output_ref,
            workspace_ref,
        ) = refs
        world, column = emit.split(lane, columns)
        at = _world_reader(emit, world, spans)

        @emit.loop(bodies)
        def _(body_index: ir.Value) -> None:
            for component in range(6):
                emit.store(
                    emit.load(force_ref, at(4), body_index, component, column),
                    workspace_ref,
                    world,
                    body_index,
                    component,
                    column,
                )

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            edge = emit.reversed_edge(step, edges)
            child = emit.gather_index(
                _index(emit, child_ref, at(3), edge, children_shared), bodies
            )
            child_force = _column(emit, workspace_ref, world, child, column=column)
            emit.store(
                emit.dot(_vector(emit, subspace_ref, at(1), edge), child_force),
                output_ref,
                world,
                edge,
                column,
            )
            update = _transposed_action(
                emit, _matrix(emit, transform_ref, at(0), edge), child_force
            )
            parent, inside = emit.scatter_index(
                _index(emit, parent_ref, at(2), edge, parents_shared), bodies
            )
            with emit.when(inside):
                for component in range(6):
                    emit.store(
                        emit.add(
                            emit.load(workspace_ref, world, parent, component, column),
                            update[component],
                        ),
                        workspace_ref,
                        world,
                        parent,
                        component,
                        column,
                    )

    itemsize = dtype.itemsize
    lanes = worlds * columns
    out_type = (
        jax.ShapeDtypeStruct((worlds, edges, columns), dtype),
        jax.ShapeDtypeStruct((worlds, bodies, 6, columns), dtype),
    )
    (effort, _) = _launch(
        body,
        operands,
        out_type,
        dtype=dtype,
        index_dtype=np.dtype(parents.dtype),
        lanes=lanes,
        flops=lanes * edges * 96,
        bytes_accessed=lanes
        * (edges * (itemsize * (36 + 6 + 19) + 16) + bodies * itemsize * 6 * 2),
    )
    return (effort,)


# ---------------------------------------------------------------------------
# Primitives, derivatives, transposes and batching.
# ---------------------------------------------------------------------------


def _primitive(
    name: str,
    abstract: Callable[..., tuple[ShapedArray, ...]],
    reference: Callable[..., tuple[Array, ...]],
    native: Callable[..., tuple[Array, ...]],
    /,
) -> core.Primitive:
    primitive = core.Primitive(name)
    primitive.multiple_results = True
    primitive.def_impl(partial(dispatch.apply_primitive, primitive))
    primitive.def_abstract_eval(abstract)
    mlir.register_lowering(primitive, mlir.lower_fun(reference, multiple_results=True))
    mlir.register_lowering(
        primitive, partial(lower_mosaic_or_reference, native, reference), platform="cuda"
    )
    return primitive


_factor_p = _primitive(
    "phydrax_articulated_inertia_factor",
    _factor_abstract,
    _factor_reference,
    _factor_native,
)
_solve_p = _primitive(
    "phydrax_articulated_factor_solve",
    _solve_abstract,
    _solve_reference,
    _solve_native,
)
_forces_p = _primitive(
    "phydrax_articulated_force_reduction",
    _reduce_abstract,
    _forces_reference,
    _reduce_native,
)


def _reference_jvp(
    primitive: core.Primitive,
    reference: Callable[..., tuple[Array, ...]],
    roles: Sequence[_Role],
    primals: Sequence[Array],
    tangents: Sequence[Tangent],
    /,
    **params: object,
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    """Native primal; tangents always belong to the owning JAX reference."""

    result = tuple(primitive.bind(*primals, **params))
    active = tuple(
        position
        for position, (primal, tangent, role) in enumerate(
            zip(primals, tangents, roles, strict=True)
        )
        if role is _Role.WORLD
        and jnp.issubdtype(primal.dtype, jnp.floating)
        and not isinstance(tangent, ad.Zero)
    )
    if not active:
        return result, tuple(ad.Zero(jax.typeof(value)) for value in result)

    def evaluate(*values: Array) -> tuple[Array, ...]:
        arguments = list(primals)
        for position, value in zip(active, values, strict=True):
            arguments[position] = value
        return reference(*arguments, **params)

    _, tangent = jax.jvp(
        evaluate,
        tuple(primals[position] for position in active),
        tuple(tangents[position] for position in active),
    )
    return result, tuple(tangent)


def _factor_jvp(
    primals: tuple[Array, ...],
    tangents: tuple[Tangent, ...],
    *,
    has_diagonal: bool,
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    return _reference_jvp(
        _factor_p,
        _factor_reference,
        _factor_roles(has_diagonal=has_diagonal),
        primals,
        tangents,
        has_diagonal=has_diagonal,
    )


def _solve_jvp(
    primals: tuple[Array, ...],
    tangents: tuple[Tangent, ...],
    *,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    return _reference_jvp(
        _solve_p,
        _solve_reference,
        _solve_roles(has_bias=has_bias, has_convective=has_convective),
        primals,
        tangents,
        bodies=bodies,
        has_bias=has_bias,
        has_convective=has_convective,
    )


def _reduce_jvp(
    primals: tuple[Array, ...], tangents: tuple[Tangent, ...]
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    return _reference_jvp(_forces_p, _forces_reference, _REDUCE_ROLES, primals, tangents)


def _reference_transpose(
    reference: Callable[..., tuple[Array, ...]],
    linear: frozenset[int],
    cotangents: Sequence[Tangent],
    operands: Sequence[Primal],
    /,
    **params: int | bool,
) -> tuple[Tangent | None, ...]:
    """Transpose the reference in its linear operands, coefficients held fixed.

    Defined linear operands contribute an affine offset, not part of the
    linear map, and are replaced by zeros before transposition.
    """

    nonlinear = [
        position
        for position, value in enumerate(operands)
        if isinstance(value, ad.UndefinedPrimal) and position not in linear
    ]
    if nonlinear:
        raise ValueError(
            "Articulated sweeps are linear only in their right-hand-side operands; "
            "factor coefficients and topology cannot be transposed."
        )
    (cotangent,) = cotangents
    if isinstance(cotangent, ad.Zero):
        return tuple(
            ad.Zero(value.aval) if isinstance(value, ad.UndefinedPrimal) else None
            for value in operands
        )

    def evaluate(*values: Array) -> Array:
        supplied = iter(values)
        arguments: list[Array] = []
        for position, value in enumerate(operands):
            if isinstance(value, ad.UndefinedPrimal):
                arguments.append(next(supplied))
            elif position in linear:
                arguments.append(jnp.zeros(value.shape, value.dtype))
            else:
                arguments.append(value)
        return reference(*arguments, **params)[0]

    templates = tuple(
        jax.ShapeDtypeStruct(value.aval.shape, value.aval.dtype)
        for value in operands
        if isinstance(value, ad.UndefinedPrimal)
    )
    pullback = iter(jax.linear_transpose(evaluate, *templates)(cotangent))
    return tuple(
        next(pullback) if isinstance(value, ad.UndefinedPrimal) else None
        for value in operands
    )


def _reference_multi_transpose(
    reference: Callable[..., tuple[Array, ...]],
    linear: frozenset[int],
    cotangents: Sequence[Tangent],
    operands: Sequence[Primal],
    /,
    **params: object,
) -> tuple[Tangent | None, ...]:
    """Multi-output transpose of a reference in its linear operands."""

    nonlinear = [
        position
        for position, value in enumerate(operands)
        if isinstance(value, ad.UndefinedPrimal) and position not in linear
    ]
    if nonlinear:
        raise ValueError(
            "Articulated sweeps are linear only in their right-hand-side operands; "
            "factor coefficients and topology cannot be transposed."
        )
    if all(isinstance(cotangent, ad.Zero) for cotangent in cotangents):
        return tuple(
            ad.Zero(value.aval) if isinstance(value, ad.UndefinedPrimal) else None
            for value in operands
        )

    def _materialize_cotangent(cotangent: Tangent, /) -> Array:
        if isinstance(cotangent, ad.Zero):
            aval = cotangent.aval
            if not isinstance(aval, ShapedArray):
                raise TypeError("Articulated sweep cotangent requires ShapedArray aval.")
            return jnp.zeros(aval.shape, dtype=aval.dtype)
        return cotangent

    materialized = tuple(_materialize_cotangent(cotangent) for cotangent in cotangents)

    def evaluate(*values: Array) -> tuple[Array, ...]:
        supplied = iter(values)
        arguments: list[Array] = []
        for position, value in enumerate(operands):
            if isinstance(value, ad.UndefinedPrimal):
                arguments.append(next(supplied))
            elif position in linear:
                arguments.append(jnp.zeros(value.shape, value.dtype))
            else:
                arguments.append(value)
        return reference(*arguments, **params)

    templates = tuple(
        jax.ShapeDtypeStruct(value.aval.shape, value.aval.dtype)
        for value in operands
        if isinstance(value, ad.UndefinedPrimal)
    )
    pullback = iter(jax.linear_transpose(evaluate, *templates)(materialized))
    return tuple(
        next(pullback) if isinstance(value, ad.UndefinedPrimal) else None
        for value in operands
    )


def _solve_transpose(
    cotangents: Sequence[Tangent],
    *operands: Primal,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[Tangent | None, ...]:
    linear = frozenset(
        (7,) + ((8,) if has_bias else ()) + ((9,) if has_convective else ())
    )
    return _reference_transpose(
        _solve_reference,
        linear,
        cotangents,
        operands,
        bodies=bodies,
        has_bias=has_bias,
        has_convective=has_convective,
    )


def _reduce_transpose(
    cotangents: Sequence[Tangent], *operands: Primal
) -> tuple[Tangent | None, ...]:
    return _reference_transpose(_forces_reference, frozenset((4,)), cotangents, operands)


def _world_batch(
    primitive: core.Primitive,
    reference: Callable[..., tuple[Array, ...]],
    roles: Sequence[_Role],
    operands: Sequence[Array],
    axes: Sequence[int | None],
    /,
    **params: object,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    """Fold a mapped axis into the world axis and bind the primitive once.

    The folded world count is ``size * W``. Unmapped numerical operands of
    world extent one stay shared (never copied per world), mapped operands of
    full world extent are reshaped in place, and topology indices are
    broadcast per world when any topology is mapped or per-world. Partially
    shared nesting that a single shared/full extent cannot express — an
    unmapped operand already spanning ``W > 1`` worlds, a mapped operand of
    extent one beside ``W > 1`` worlds, or a mapped placeholder — maps the
    canonical reference instead of copying numerical data.
    """

    if all(axis is None for axis in axes):
        result = tuple(primitive.bind(*operands, **params))
        return result, (None,) * len(result)

    def mapped_reference() -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
        result = jax.vmap(partial(reference, **params), in_axes=tuple(axes))(*operands)
        return tuple(result), (0,) * len(result)

    size = next(
        operand.shape[axis]
        for operand, axis in zip(operands, axes, strict=True)
        if axis is not None
    )
    logical = [
        operand.shape
        if axis is None
        else operand.shape[:axis] + operand.shape[axis + 1 :]
        for operand, axis in zip(operands, axes, strict=True)
    ]
    worlds = _world_count(logical, roles)
    folded: list[Array] = []
    for operand, axis, role, shape in zip(operands, axes, roles, logical, strict=True):
        if role is _Role.PLACEHOLDER:
            if axis is not None:
                return mapped_reference()
            folded.append(operand)
        elif role is _Role.INDEX:
            if axis is None and (len(shape) == 1 or shape[0] == 1):
                # Shared topology remains valid for every folded world.
                folded.append(operand)
                continue
            topology = (
                jnp.broadcast_to(operand, (size,) + operand.shape)
                if axis is None
                else jnp.moveaxis(operand, axis, 0)
            )
            if topology.ndim == 2:
                topology = topology[:, None, :]
            # Integer topology is small; numerical operands are never tiled.
            topology = jnp.broadcast_to(topology, (size, worlds, topology.shape[-1]))
            folded.append(topology.reshape((size * worlds, topology.shape[-1])))
        elif axis is None:
            if shape[0] != 1:
                return mapped_reference()
            folded.append(operand)
        else:
            if shape[0] != worlds:
                return mapped_reference()
            numerical = jnp.moveaxis(operand, axis, 0)
            folded.append(numerical.reshape((size * worlds,) + numerical.shape[2:]))
    result = tuple(primitive.bind(*folded, **params))
    return (
        tuple(value.reshape((size, worlds) + value.shape[1:]) for value in result),
        (0,) * len(result),
    )


def _factor_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    *,
    has_diagonal: bool,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    return _world_batch(
        _factor_p,
        _factor_reference,
        _factor_roles(has_diagonal=has_diagonal),
        operands,
        axes,
        has_diagonal=has_diagonal,
    )


def _solve_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    *,
    bodies: int,
    has_bias: bool,
    has_convective: bool,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    return _world_batch(
        _solve_p,
        _solve_reference,
        _solve_roles(has_bias=has_bias, has_convective=has_convective),
        operands,
        axes,
        bodies=bodies,
        has_bias=has_bias,
        has_convective=has_convective,
    )


def _reduce_batch(
    operands: tuple[Array, ...], axes: tuple[int | None, ...]
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    return _world_batch(_forces_p, _forces_reference, _REDUCE_ROLES, operands, axes)


ad.primitive_jvps[_factor_p] = _factor_jvp
batching.primitive_batchers[_factor_p] = _factor_batch
ad.primitive_jvps[_solve_p] = _solve_jvp
ad.primitive_transposes[_solve_p] = _solve_transpose
batching.primitive_batchers[_solve_p] = _solve_batch
ad.primitive_jvps[_forces_p] = _reduce_jvp
ad.primitive_transposes[_forces_p] = _reduce_transpose
batching.primitive_batchers[_forces_p] = _reduce_batch


# ---------------------------------------------------------------------------
# Single-world interfaces.
# ---------------------------------------------------------------------------


def _array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError(f"{name} must be a real floating array.")
    return array


def _topology(parents: ArrayLike, children: ArrayLike, /) -> tuple[Array, Array]:
    parent = jnp.asarray(parents)
    child = jnp.asarray(children)
    if not jnp.issubdtype(parent.dtype, jnp.integer) or not jnp.issubdtype(
        child.dtype, jnp.integer
    ):
        raise TypeError("parents and children must be integer arrays.")
    if parent.ndim != 1 or parent.shape != child.shape:
        raise ValueError("parents and children must be one-dimensional edge arrays.")
    return parent, child


def factor_articulated_inertia(
    spatial_inertia: ArrayLike,
    transforms: ArrayLike,
    subspaces: ArrayLike,
    moving: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    /,
    *,
    diagonal_augmentation: ArrayLike | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Factor one tree's spatial inertias by the reverse articulated recurrence.

    Shapes: ``spatial_inertia`` ``(C, 6, 6)``, ``transforms`` ``(E, 6, 6)``,
    ``subspaces`` ``(E, 6)``, boolean ``moving`` ``(E,)``, integer
    ``parents``/``children`` ``(E,)``, and optional ``diagonal_augmentation``
    ``(E,)`` added to moving edge pivots. Returns final articulated inertias
    ``(C, 6, 6)``, projected columns ``(E, 6)``, pivots, pivot scales and
    reciprocal pivots ``(E,)``. A pivot is inverted only on a moving edge when
    finite and nonzero; otherwise its reciprocal is zero and the complete child
    inertia is transmitted. Floating operands may differ in dtype: the inertia
    carries the spatial-inertia dtype, edge results the transform dtype, and
    every step computes in the promoted type of its operands.
    """

    spatial = _array(spatial_inertia, "spatial_inertia")
    transform = _array(transforms, "transforms")
    subspace = _array(subspaces, "subspaces")
    mask = jnp.asarray(moving)
    if mask.dtype != jnp.bool_:
        raise TypeError("moving must be a boolean edge mask.")
    parent, child = _topology(parents, children)
    has_diagonal = diagonal_augmentation is not None
    placeholder = jnp.zeros((), dtype=transform.dtype)
    diag = (
        placeholder
        if diagonal_augmentation is None
        else _array(diagonal_augmentation, "diagonal_augmentation")[None]
    )
    articulated, projected, pivots, scales, reciprocal = _factor_p.bind(
        spatial[None],
        transform[None],
        subspace[None],
        mask[None],
        parent,
        child,
        diag,
        has_diagonal=has_diagonal,
    )
    return articulated[0], projected[0], pivots[0], scales[0], reciprocal[0]


def solve_articulated_factor(
    articulated: ArrayLike,
    transforms: ArrayLike,
    subspaces: ArrayLike,
    projected: ArrayLike,
    reciprocal: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    edge_effort: ArrayLike,
    body_bias: ArrayLike | None,
    edge_convective: ArrayLike | None,
    /,
) -> Array:
    """Substitute ``(E, K)`` edge-effort columns through one articulated factor.

    One operation owns the reverse and forward substitutions. ``body_bias``
    ``(C, 6, K)`` seeds the reverse body forces and ``edge_convective``
    ``(E, 6, K)`` adds edge convective accelerations; ``None`` omits either
    term. Returns edge accelerations ``(E, K)``; fixed edges return zero rates
    unless a nonfinite value reaches them. The caller owns DOF gather/scatter.
    Scalar efforts, accelerations and the result carry the ``articulated``
    dtype; a supplied ``body_bias`` keeps its own carry dtype.
    """

    inertia = _array(articulated, "articulated")
    dtype = np.dtype(inertia.dtype)
    if inertia.ndim != 3:
        raise ValueError("articulated must have (body, 6, 6) shape.")
    transform = _array(transforms, "transforms")
    subspace = _array(subspaces, "subspaces")
    projection = _array(projected, "projected")
    inverse = _array(reciprocal, "reciprocal")
    effort = _array(edge_effort, "edge_effort")
    parent, child = _topology(parents, children)
    if effort.ndim != 2:
        raise ValueError("edge_effort must have (edge, column) shape.")
    placeholder = jnp.zeros((), dtype=dtype)
    has_bias = body_bias is not None
    has_convective = edge_convective is not None
    bias = placeholder
    if body_bias is not None:
        bias = _array(body_bias, "body_bias")[None]
    convective = placeholder
    if edge_convective is not None:
        convective = _array(edge_convective, "edge_convective")[None]
    (acceleration,) = _solve_p.bind(
        inertia[None] if has_convective else placeholder,
        transform[None],
        subspace[None],
        projection[None],
        inverse[None],
        parent,
        child,
        effort[None],
        bias,
        convective,
        bodies=inertia.shape[0],
        has_bias=has_bias,
        has_convective=has_convective,
    )
    return acceleration[0]


def reduce_articulated_forces(
    transforms: ArrayLike,
    subspaces: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    body_force: ArrayLike,
    /,
) -> Array:
    """Accumulate ``(C, 6, K)`` body force columns into ``(E, K)`` edge efforts.

    One reverse traversal computes ``S_eᵀ f_child`` before transmitting
    ``X_eᵀ f_child`` to the parent. Columns are independent. The force carry
    keeps the ``body_force`` dtype; efforts are returned in the promoted type
    of subspace and force.
    """

    force = _array(body_force, "body_force")
    transform = _array(transforms, "transforms")
    subspace = _array(subspaces, "subspaces")
    if force.ndim != 3:
        raise ValueError("body_force must have (body, 6, column) shape.")
    parent, child = _topology(parents, children)
    (effort,) = _forces_p.bind(
        transform[None], subspace[None], parent, child, force[None]
    )
    return effort[0]


# ---------------------------------------------------------------------------
# Block-DOF articulated sweeps (multi-DOF edges and floating/multi-root trees).
# ---------------------------------------------------------------------------


def _validate_free_roots(
    free_root_indices: Sequence[int], bodies: int, /
) -> tuple[int, ...]:
    if isinstance(free_root_indices, (str, bytes)):
        raise TypeError("free_root_indices must be a sequence of integer body indices.")
    resolved: list[int] = []
    for value in free_root_indices:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("free_root_indices entries must be integers.")
        index = int(value)
        if not (0 <= index < bodies):
            raise ValueError(
                f"free_root_indices entry {index} is outside body capacity {bodies}."
            )
        resolved.append(index)
    if len(set(resolved)) != len(resolved):
        raise ValueError("free_root_indices must be unique.")
    return tuple(resolved)


def _validate_block_geometry(
    transforms: Array,
    subspaces: Array,
    dof_widths: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    /,
) -> tuple[Array, Array, Array, int, int]:
    if transforms.ndim != 3 or transforms.shape[1:] != (6, 6):
        raise ValueError("transforms must have shape (edge, 6, 6).")
    edges = transforms.shape[0]
    if subspaces.ndim != 3 or subspaces.shape[:2] != (edges, 6):
        raise ValueError(f"subspaces must have shape ({edges}, 6, max_d).")
    max_d = subspaces.shape[2]
    if not (1 <= max_d <= 6):
        raise ValueError("Block subspace width max_d must lie in [1, 6].")
    widths = jnp.asarray(dof_widths)
    if not jnp.issubdtype(widths.dtype, jnp.integer):
        raise TypeError("dof_widths must be an integer edge array.")
    if widths.shape != (edges,):
        raise ValueError(f"dof_widths must have shape ({edges},).")
    parent, child = _topology(parents, children)
    if parent.shape != (edges,):
        raise ValueError(f"parents and children must have shape ({edges},).")
    return widths, parent, child, edges, max_d


def _cholesky_small(matrix: Array, /) -> tuple[Array, Array]:
    """Unrolled lower-triangular Cholesky for tiny symmetric blocks (dim <= 6).

    Returns ``(safe_lower, positive)``. When any Schur-complement pivot is
    non-positive or nonfinite, ``positive`` is false and ``safe_lower`` falls
    back to the identity so downstream solves and gradients remain finite.
    """

    dim = matrix.shape[0]
    dtype = matrix.dtype
    sym = 0.5 * (matrix + matrix.T)
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    rows: list[list[Array]] = [[zero for _ in range(dim)] for _ in range(dim)]
    positive = jnp.all(jnp.isfinite(sym))
    for j in range(dim):
        diag_val = sym[j, j]
        for k in range(j):
            diag_val = diag_val - rows[j][k] * rows[j][k]
        step_ok = jnp.isfinite(diag_val) & (diag_val > 0.0)
        positive = positive & step_ok
        l_jj = jnp.sqrt(jnp.where(step_ok, diag_val, one))
        rows[j][j] = l_jj
        for i in range(j + 1, dim):
            off_val = sym[i, j]
            for k in range(j):
                off_val = off_val - rows[i][k] * rows[j][k]
            rows[i][j] = off_val / l_jj
    lower = jnp.stack([jnp.stack(row) for row in rows])
    return jnp.where(positive, lower, jnp.eye(dim, dtype=dtype)), positive


def _solve_lower_small(lower: Array, rhs: Array, /) -> Array:
    """Solve ``L y = rhs`` for tiny lower-triangular ``L`` ``(d, d)`` and ``rhs`` ``(d, K)``."""

    dim = lower.shape[0]
    solved: list[Array] = []
    for i in range(dim):
        acc = rhs[i]
        for k in range(i):
            acc = acc - lower[i, k] * solved[k]
        solved.append(acc / lower[i, i])
    return jnp.stack(solved, axis=0)


def _solve_upper_t_small(lower: Array, rhs: Array, /) -> Array:
    """Solve ``Lᵀ x = rhs`` for tiny lower-triangular ``L`` ``(d, d)`` and ``rhs`` ``(d, K)``."""

    dim = lower.shape[0]
    solved_rev: list[Array] = []
    for i in range(dim - 1, -1, -1):
        acc = rhs[i]
        for offset, prev in enumerate(solved_rev):
            k = dim - 1 - offset
            acc = acc - lower[k, i] * prev
        solved_rev.append(acc / lower[i, i])
    solved_rev.reverse()
    return jnp.stack(solved_rev, axis=0)


def _cholesky_solve_small(lower: Array, rhs: Array, /) -> Array:
    """Solve ``(L Lᵀ) x = rhs`` for tiny Cholesky factor ``L`` ``(d, d)``."""

    return _solve_upper_t_small(lower, _solve_lower_small(lower, rhs))


def _factor_block_edge(
    child_inertia: Array,
    transform: Array,
    subspace: Array,
    width: Array,
    aug_edge: Array,
    max_d: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Factor one edge's ``max_d x max_d`` block and return the parent inertia update."""

    active = jnp.arange(max_d, dtype=width.dtype) < width
    sub = jnp.where(active[None, :], subspace, jnp.asarray(0.0, dtype=subspace.dtype))
    diag_e = jnp.where(active, aug_edge, jnp.asarray(0.0, dtype=aug_edge.dtype))
    projected = child_inertia @ sub
    raw_pivot = sub.T @ projected + jnp.diag(diag_e)
    active_2d = active[:, None] & active[None, :]
    pivot_d = jnp.where(active_2d, raw_pivot, jnp.eye(max_d, dtype=raw_pivot.dtype))
    scale = jnp.sum(
        jnp.abs(sub) * (jnp.abs(child_inertia) @ jnp.abs(sub)), axis=0
    ) + jnp.abs(diag_e)
    chol_l, chol_ok = _cholesky_small(pivot_d)
    positive = chol_ok & jnp.all(jnp.isfinite(raw_pivot))
    solved = _solve_lower_small(chol_l, projected.T)
    masked_solved = jnp.where(
        active[:, None] & positive, solved, jnp.asarray(0.0, dtype=solved.dtype)
    )
    reduced = child_inertia - masked_solved.T @ masked_solved
    reduced = 0.5 * (reduced + reduced.T)
    parent_update = transform.T @ reduced @ transform
    return parent_update, projected, pivot_d, chol_l, scale, positive


def _factor_blocks_world(
    spatial: Array,
    transform: Array,
    subspace: Array,
    widths: Array,
    parent: Array,
    child: Array,
    aug_in: Array,
    root_diag_in: Array,
    /,
    *,
    free_roots: tuple[int, ...],
    has_diagonal: bool,
    has_root_diagonal: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Single-world reference block-Cholesky ABA factorization."""

    edges = transform.shape[0]
    max_d = subspace.shape[2]
    widths = jnp.asarray(widths)
    parent = jnp.asarray(parent)
    child = jnp.asarray(child)
    edge_dtype = jnp.result_type(spatial, transform, subspace)
    if has_diagonal:
        aug = aug_in
        edge_dtype = jnp.result_type(edge_dtype, aug)
    else:
        aug = jnp.zeros((edges, max_d), dtype=edge_dtype)
    root_count = len(free_roots)
    root_diag = (
        root_diag_in
        if has_root_diagonal
        else jnp.zeros((root_count, 6), dtype=spatial.dtype)
    )
    initial = (
        spatial,
        jnp.zeros((edges, 6, max_d), dtype=edge_dtype),
        jnp.zeros((edges, max_d, max_d), dtype=edge_dtype),
        jnp.zeros((edges, max_d, max_d), dtype=edge_dtype),
        jnp.zeros((edges, max_d), dtype=edge_dtype),
        jnp.ones((edges,), dtype=jnp.bool_),
    )
    if edges > 0:
        type _BlockFactorCarry = tuple[Array, Array, Array, Array, Array, Array]

        def reverse_edge(index: Array, carry: _BlockFactorCarry) -> _BlockFactorCarry:
            inertia, projected, pivots_d, chol_l, scales, edge_pos = carry
            edge = edges - 1 - index
            update, proj_e, piv_e, l_e, scale_e, pos_e = _factor_block_edge(
                inertia[child[edge]],
                transform[edge],
                subspace[edge],
                widths[edge],
                aug[edge],
                max_d,
            )
            inertia = _add_to_carry(inertia, parent[edge], update)
            return (
                inertia,
                projected.at[edge].set(proj_e.astype(projected.dtype)),
                pivots_d.at[edge].set(piv_e.astype(pivots_d.dtype)),
                chol_l.at[edge].set(l_e.astype(chol_l.dtype)),
                scales.at[edge].set(scale_e.astype(scales.dtype)),
                edge_pos.at[edge].set(pos_e),
            )

        articulated, projected, pivots_d, chol_l, scales, edge_positive = (
            jax.lax.fori_loop(0, edges, reverse_edge, initial)
        )
    else:
        articulated, projected, pivots_d, chol_l, scales, edge_positive = initial

    if root_count == 0:
        root_chol_l = jnp.zeros((0, 6, 6), dtype=articulated.dtype)
        root_positive = jnp.ones((0,), dtype=jnp.bool_)
    else:
        root_idx = jnp.asarray(free_roots, dtype=jnp.int32)
        root_inertias = articulated[root_idx] + jax.vmap(jnp.diag)(root_diag)
        root_chol_l, root_positive = jax.vmap(_cholesky_small)(root_inertias)
    return (
        articulated,
        projected,
        pivots_d,
        chol_l,
        scales,
        edge_positive,
        root_chol_l,
        root_positive,
    )


def _factor_blocks_roles(
    *, has_diagonal: bool, has_root_diagonal: bool
) -> tuple[_Role, ...]:
    world, index, placeholder = _Role.WORLD, _Role.INDEX, _Role.PLACEHOLDER
    return (
        world,
        world,
        world,
        index,
        index,
        index,
        world if has_diagonal else placeholder,
        world if has_root_diagonal else placeholder,
    )


def _factor_blocks_reference(
    spatial: Array,
    transform: Array,
    subspace: Array,
    widths: Array,
    parent: Array,
    child: Array,
    aug_in: Array,
    root_diag_in: Array,
    *,
    free_roots: tuple[int, ...],
    has_diagonal: bool,
    has_root_diagonal: bool,
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(
            _factor_blocks_world,
            free_roots=free_roots,
            has_diagonal=has_diagonal,
            has_root_diagonal=has_root_diagonal,
        ),
        _factor_blocks_roles(
            has_diagonal=has_diagonal, has_root_diagonal=has_root_diagonal
        ),
        (spatial, transform, subspace, widths, parent, child, aug_in, root_diag_in),
    )


def _factor_blocks_abstract(
    spatial: ShapedArray,
    transform: ShapedArray,
    subspace: ShapedArray,
    widths: ShapedArray,
    parent: ShapedArray,
    child: ShapedArray,
    aug_in: ShapedArray,
    root_diag_in: ShapedArray,
    *,
    free_roots: tuple[int, ...],
    has_diagonal: bool,
    has_root_diagonal: bool,
) -> tuple[ShapedArray, ...]:
    roles = _factor_blocks_roles(
        has_diagonal=has_diagonal, has_root_diagonal=has_root_diagonal
    )
    worlds = _world_count(
        [
            spatial.shape,
            transform.shape,
            subspace.shape,
            widths.shape,
            parent.shape,
            child.shape,
            aug_in.shape,
            root_diag_in.shape,
        ],
        roles,
    )
    bodies = spatial.shape[1]
    edges = transform.shape[1]
    max_d = subspace.shape[3]
    root_count = len(free_roots)
    edge_dtype = np.result_type(spatial.dtype, transform.dtype, subspace.dtype)
    if has_diagonal:
        edge_dtype = np.result_type(edge_dtype, aug_in.dtype)
    return (
        ShapedArray((worlds, bodies, 6, 6), spatial.dtype),
        ShapedArray((worlds, edges, 6, max_d), edge_dtype),
        ShapedArray((worlds, edges, max_d, max_d), edge_dtype),
        ShapedArray((worlds, edges, max_d, max_d), edge_dtype),
        ShapedArray((worlds, edges, max_d), edge_dtype),
        ShapedArray((worlds, edges), np.dtype(np.bool_)),
        ShapedArray((worlds, root_count, 6, 6), spatial.dtype),
        ShapedArray((worlds, root_count), np.dtype(np.bool_)),
    )


def _emit_cholesky_small(
    emit: _Emitter, matrix: list[list[ir.Value]], dim: int, /
) -> tuple[list[list[ir.Value]], ir.Value]:
    """Emit unrolled lower-triangular Cholesky for tiny symmetric SSA matrix."""
    half = emit._mgpu.c(0.5, emit.real)
    sym = [
        [emit.mul(half, emit.add(matrix[i][j], matrix[j][i])) for j in range(dim)]
        for i in range(dim)
    ]
    positive = emit._mgpu.c(1, emit.i1)
    for i in range(dim):
        for j in range(dim):
            positive = emit.both(positive, emit.finite(sym[i][j]))
    rows: list[list[ir.Value]] = [[emit.zero for _ in range(dim)] for _ in range(dim)]
    for j in range(dim):
        diag_val = sym[j][j]
        for k in range(j):
            diag_val = emit.sub(diag_val, emit.mul(rows[j][k], rows[j][k]))
        step_ok = emit.both(emit.finite(diag_val), emit.gt(diag_val, emit.zero))
        positive = emit.both(positive, step_ok)
        l_jj = emit.sqrt(emit.select(step_ok, diag_val, emit.one))
        rows[j][j] = l_jj
        for i in range(j + 1, dim):
            off_val = sym[i][j]
            for k in range(j):
                off_val = emit.sub(off_val, emit.mul(rows[i][k], rows[j][k]))
            rows[i][j] = emit.div(off_val, l_jj)
    safe = [
        [
            emit.select(positive, rows[i][j], emit.one if i == j else emit.zero)
            for j in range(dim)
        ]
        for i in range(dim)
    ]
    return safe, positive


def _emit_solve_lower(
    emit: _Emitter, lower: list[list[ir.Value]], rhs: Sequence[ir.Value], dim: int, /
) -> list[ir.Value]:
    solved: list[ir.Value] = []
    for i in range(dim):
        acc = rhs[i]
        for k in range(i):
            acc = emit.sub(acc, emit.mul(lower[i][k], solved[k]))
        solved.append(emit.div(acc, lower[i][i]))
    return solved


def _emit_solve_upper_t(
    emit: _Emitter, lower: list[list[ir.Value]], rhs: Sequence[ir.Value], dim: int, /
) -> list[ir.Value]:
    solved_rev: list[ir.Value] = []
    for i in range(dim - 1, -1, -1):
        acc = rhs[i]
        for offset, prev in enumerate(solved_rev):
            k = dim - 1 - offset
            acc = emit.sub(acc, emit.mul(lower[k][i], prev))
        solved_rev.append(emit.div(acc, lower[i][i]))
    solved_rev.reverse()
    return solved_rev


def _emit_cholesky_solve_small(
    emit: _Emitter, lower: list[list[ir.Value]], rhs: Sequence[ir.Value], dim: int, /
) -> list[ir.Value]:
    return _emit_solve_upper_t(emit, lower, _emit_solve_lower(emit, lower, rhs, dim), dim)


def _emit_active_dof_mask(
    emit: _Emitter, raw_w: ir.Value, max_d: int, /
) -> list[ir.Value]:
    return [emit.int_lt(emit._mgpu.c(d, emit.integer), raw_w) for d in range(max_d)]


def _emit_load_aosoa_mat(
    emit: _Emitter,
    ref: ir.Value,
    span: bool,
    tile: ir.Value,
    warp_lane: ir.Value,
    edge: ir.Value,
    rows: int,
    cols: int,
    /,
) -> list[list[ir.Value]]:
    return [
        [_aosoa_load(emit, ref, span, tile, warp_lane, edge, r, c) for c in range(cols)]
        for r in range(rows)
    ]


def _emit_load_masked_6xd(
    emit: _Emitter,
    ref: ir.Value,
    span: bool,
    tile: ir.Value,
    warp_lane: ir.Value,
    edge: ir.Value,
    active: Sequence[ir.Value],
    max_d: int,
    /,
) -> list[list[ir.Value]]:
    return [
        [
            emit.select(
                active[d],
                _aosoa_load(emit, ref, span, tile, warp_lane, edge, r, d),
                emit.zero,
            )
            for d in range(max_d)
        ]
        for r in range(6)
    ]


class _FactorBlockRefs(NamedTuple):
    spatial: ir.Value
    transform: ir.Value
    subspace: ir.Value
    widths: ir.Value
    parent: ir.Value
    child: ir.Value
    aug: ir.Value | None
    rdiag: ir.Value | None
    art: ir.Value
    proj: ir.Value
    piv: ir.Value
    chol: ir.Value
    scale: ir.Value
    epos: ir.Value
    rchol: ir.Value | None
    rpos: ir.Value | None


class _BlockIndexLayout(NamedTuple):
    spans: tuple[bool, ...]
    widths_shared: bool
    parents_shared: bool
    children_shared: bool
    bodies: int
    edges: int
    max_d: int


def _emit_factor_block_edge(
    emit: _Emitter,
    tile: ir.Value,
    warp_lane: ir.Value,
    step: ir.Value,
    refs: _FactorBlockRefs,
    layout: _BlockIndexLayout,
    /,
) -> None:
    """Emit one reverse-pass block-Cholesky ABA factorization edge."""
    spans = layout.spans
    bodies, edges, max_d = layout.bodies, layout.edges, layout.max_d
    edge = emit.reversed_edge(step, edges)
    raw_w = _aosoa_load(
        emit, refs.widths, (not layout.widths_shared) and spans[3], tile, warp_lane, edge
    )
    raw_p = _aosoa_load(
        emit, refs.parent, (not layout.parents_shared) and spans[4], tile, warp_lane, edge
    )
    raw_c = _aosoa_load(
        emit, refs.child, (not layout.children_shared) and spans[5], tile, warp_lane, edge
    )
    c_idx = emit.gather_index(raw_c, bodies)
    p_idx, p_in = emit.scatter_index(raw_p, bodies)
    child_i = [
        [emit.load(refs.art, tile, c_idx, r, c, warp_lane) for c in range(6)]
        for r in range(6)
    ]
    x_mat = _emit_load_aosoa_mat(
        emit, refs.transform, spans[1], tile, warp_lane, edge, 6, 6
    )
    active = _emit_active_dof_mask(emit, raw_w, max_d)
    sub = _emit_load_masked_6xd(
        emit, refs.subspace, spans[2], tile, warp_lane, edge, active, max_d
    )
    diag_e = [
        emit.select(
            active[d],
            _aosoa_load(emit, refs.aug, spans[6], tile, warp_lane, edge, d),
            emit.zero,
        )
        if refs.aug is not None
        else emit.zero
        for d in range(max_d)
    ]
    proj = [
        [emit.dot(child_i[r], [sub[k][d] for k in range(6)]) for d in range(max_d)]
        for r in range(6)
    ]
    raw_piv = [
        [
            emit.add(
                emit.dot([sub[k][i] for k in range(6)], [proj[k][j] for k in range(6)]),
                diag_e[i] if i == j else emit.zero,
            )
            for j in range(max_d)
        ]
        for i in range(max_d)
    ]
    piv_d = [
        [
            emit.select(
                emit.both(active[i], active[j]),
                raw_piv[i][j],
                emit.one if i == j else emit.zero,
            )
            for j in range(max_d)
        ]
        for i in range(max_d)
    ]
    chol_l, pos = _emit_cholesky_small(emit, piv_d, max_d)
    for i in range(max_d):
        for j in range(max_d):
            pos = emit.both(pos, emit.finite(raw_piv[i][j]))
    solved_cols = [
        _emit_solve_lower(emit, chol_l, [proj[k][d] for d in range(max_d)], max_d)
        for k in range(6)
    ]
    masked = [
        [
            emit.select(emit.both(active[d], pos), solved_cols[k][d], emit.zero)
            for d in range(max_d)
        ]
        for k in range(6)
    ]
    half = emit._mgpu.c(0.5, emit.real)
    red_raw = [
        [emit.sub(child_i[r][c], emit.dot(masked[r], masked[c])) for c in range(6)]
        for r in range(6)
    ]
    red = [
        [emit.mul(half, emit.add(red_raw[r][c], red_raw[c][r])) for c in range(6)]
        for r in range(6)
    ]
    rx = [
        [emit.dot(red[r], [x_mat[k][c] for k in range(6)]) for c in range(6)]
        for r in range(6)
    ]
    upd = [
        [
            emit.dot([x_mat[k][r] for k in range(6)], [rx[k][c] for k in range(6)])
            for c in range(6)
        ]
        for r in range(6)
    ]
    with emit.when(p_in):
        for r in range(6):
            for c in range(6):
                old = emit.load(refs.art, tile, p_idx, r, c, warp_lane)
                emit.store(
                    emit.add(old, upd[r][c]), refs.art, tile, p_idx, r, c, warp_lane
                )
    for r in range(6):
        for d in range(max_d):
            emit.store(proj[r][d], refs.proj, tile, edge, r, d, warp_lane)
    for i in range(max_d):
        abs_s = [emit.abs(sub[k][i]) for k in range(6)]
        abs_i_s = [
            emit.dot([emit.abs(child_i[r][k]) for k in range(6)], abs_s) for r in range(6)
        ]
        sc_i = emit.add(emit.dot(abs_s, abs_i_s), emit.abs(diag_e[i]))
        emit.store(sc_i, refs.scale, tile, edge, i, warp_lane)
        for j in range(max_d):
            emit.store(piv_d[i][j], refs.piv, tile, edge, i, j, warp_lane)
            emit.store(chol_l[i][j], refs.chol, tile, edge, i, j, warp_lane)
    emit.store(emit.select(pos, emit.one, emit.zero), refs.epos, tile, edge, warp_lane)


def _emit_factor_block_roots(
    emit: _Emitter,
    tile: ir.Value,
    warp_lane: ir.Value,
    refs: _FactorBlockRefs,
    spans: tuple[bool, ...],
    free_roots: tuple[int, ...],
    /,
) -> None:
    """Emit 6x6 articulated-inertia Cholesky factors for free root bodies."""
    if refs.rchol is None or refs.rpos is None:
        return
    for r_slot, root_body in enumerate(free_roots):
        r_mat = [
            [
                emit.add(
                    emit.load(refs.art, tile, root_body, r, c, warp_lane),
                    _aosoa_load(emit, refs.rdiag, spans[7], tile, warp_lane, r_slot, r)
                    if (r == c and refs.rdiag is not None)
                    else emit.zero,
                )
                for c in range(6)
            ]
            for r in range(6)
        ]
        r_l, r_ok = _emit_cholesky_small(emit, r_mat, 6)
        for r in range(6):
            for c in range(6):
                emit.store(r_l[r][c], refs.rchol, tile, r_slot, r, c, warp_lane)
        emit.store(
            emit.select(r_ok, emit.one, emit.zero), refs.rpos, tile, r_slot, warp_lane
        )


def _factor_blocks_native(
    spatial: Array,
    transform: Array,
    subspace: Array,
    widths: Array,
    parent: Array,
    child: Array,
    aug_in: Array,
    root_diag_in: Array,
    *,
    free_roots: tuple[int, ...],
    has_diagonal: bool,
    has_root_diagonal: bool,
) -> tuple[Array, ...]:
    operands = (spatial, transform, subspace, widths, parent, child, aug_in, root_diag_in)
    roles = _factor_blocks_roles(
        has_diagonal=has_diagonal, has_root_diagonal=has_root_diagonal
    )
    worlds = _world_count([operand.shape for operand in operands], roles)
    bodies = spatial.shape[1]
    edges = transform.shape[1]
    max_d = subspace.shape[3]
    root_count = len(free_roots)
    dtype = np.dtype(spatial.dtype)
    floating = [spatial, transform, subspace]
    if has_diagonal:
        floating.append(aug_in)
    if has_root_diagonal:
        floating.append(root_diag_in)
    world_tiles = (worlds + _WARP_SIZE - 1) // _WARP_SIZE
    padded_worlds = world_tiles * _WARP_SIZE
    if not _admitted(
        floating=floating,
        indices=(widths, parent, child),
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=padded_worlds,
        columns=1,
        buffers=(padded_worlds * bodies * 36, padded_worlds * edges * 36),
    ):
        return _factor_blocks_reference(
            *operands,
            free_roots=free_roots,
            has_diagonal=has_diagonal,
            has_root_diagonal=has_root_diagonal,
        )
    spans = _spans_worlds(operands, roles, worlds)
    widths_shared = widths.ndim == 1
    parents_shared = parent.ndim == 1
    children_shared = child.ndim == 1
    layout = _BlockIndexLayout(
        spans=spans,
        widths_shared=widths_shared,
        parents_shared=parents_shared,
        children_shared=children_shared,
        bodies=bodies,
        edges=edges,
        max_d=max_d,
    )
    kernel_ops: list[Array] = [
        _pack_world_aosoa(spatial, spans[0]),
        _pack_world_aosoa(transform, spans[1]),
        _pack_world_aosoa(subspace, spans[2]),
        widths if widths_shared else _pack_world_aosoa(widths, spans[3]),
        parent if parents_shared else _pack_world_aosoa(parent, spans[4]),
        child if children_shared else _pack_world_aosoa(child, spans[5]),
    ]
    if has_diagonal:
        kernel_ops.append(_pack_world_aosoa(aug_in, spans[6]))
    if has_root_diagonal:
        kernel_ops.append(_pack_world_aosoa(root_diag_in, spans[7]))

    def body(
        emit: _Emitter,
        tile: ir.Value,
        warp_lane: ir.Value,
        column: ir.Value,
        refs: tuple[ir.Value, ...],
    ) -> None:
        del column
        it = iter(refs)
        f_refs = _FactorBlockRefs(
            spatial=next(it),
            transform=next(it),
            subspace=next(it),
            widths=next(it),
            parent=next(it),
            child=next(it),
            aug=next(it) if has_diagonal else None,
            rdiag=next(it) if has_root_diagonal else None,
            art=next(it),
            proj=next(it),
            piv=next(it),
            chol=next(it),
            scale=next(it),
            epos=next(it),
            rchol=next(it) if root_count > 0 else None,
            rpos=next(it) if root_count > 0 else None,
        )

        @emit.loop(bodies)
        def _(b_idx: ir.Value) -> None:
            for r in range(6):
                for c in range(6):
                    val = _aosoa_load(
                        emit, f_refs.spatial, spans[0], tile, warp_lane, b_idx, r, c
                    )
                    emit.store(val, f_refs.art, tile, b_idx, r, c, warp_lane)

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            _emit_factor_block_edge(emit, tile, warp_lane, step, f_refs, layout)

        if root_count > 0:
            _emit_factor_block_roots(emit, tile, warp_lane, f_refs, spans, free_roots)

    out_specs: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((world_tiles, bodies, 6, 6, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, edges, 6, max_d, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, edges, max_d, max_d, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, edges, max_d, max_d, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, edges, max_d, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, edges, _WARP_SIZE), dtype),
    ]
    if root_count > 0:
        out_specs.append(
            jax.ShapeDtypeStruct((world_tiles, root_count, 6, 6, _WARP_SIZE), dtype)
        )
        out_specs.append(
            jax.ShapeDtypeStruct((world_tiles, root_count, _WARP_SIZE), dtype)
        )
    itemsize = dtype.itemsize
    launched = _launch_aosoa(
        body,
        kernel_ops,
        tuple(out_specs),
        dtype=dtype,
        index_dtype=np.dtype(parent.dtype),
        worlds=worlds,
        columns=1,
        flops=worlds * (edges * 900 + root_count * 250),
        bytes_accessed=padded_worlds
        * itemsize
        * (bodies * 72 + edges * (72 + 12 * max_d)),
    )
    art_out = unpack_aosoa_warp(launched[0], worlds)
    proj_out = unpack_aosoa_warp(launched[1], worlds)
    piv_out = unpack_aosoa_warp(launched[2], worlds)
    chol_out = unpack_aosoa_warp(launched[3], worlds)
    scale_out = unpack_aosoa_warp(launched[4], worlds)
    epos_out = unpack_aosoa_warp(launched[5], worlds) > 0.5
    if root_count > 0:
        rchol_out = unpack_aosoa_warp(launched[6], worlds)
        rpos_out = unpack_aosoa_warp(launched[7], worlds) > 0.5
    else:
        rchol_out = jnp.zeros((worlds, 0, 6, 6), dtype=dtype)
        rpos_out = jnp.ones((worlds, 0), dtype=jnp.bool_)
    return (
        art_out,
        proj_out,
        piv_out,
        chol_out,
        scale_out,
        epos_out,
        rchol_out,
        rpos_out,
    )


def _solve_blocks_world(
    articulated: Array,
    transform: Array,
    subspace: Array,
    widths: Array,
    projected: Array,
    chol_l: Array,
    parent: Array,
    child: Array,
    effort: Array,
    bias_in: Array,
    conv_in: Array,
    root_l_in: Array,
    root_eff_in: Array,
    /,
    *,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[Array, Array]:
    """Single-world reference block-Cholesky ABA substitution."""

    bodies = articulated.shape[0]
    edges = transform.shape[0]
    max_d = subspace.shape[2]
    columns = effort.shape[2]
    widths = jnp.asarray(widths)
    parent = jnp.asarray(parent)
    child = jnp.asarray(child)
    root_count = len(free_roots)
    dtype = np.dtype(articulated.dtype)
    if columns == 0:
        return (
            jnp.zeros((edges, max_d, 0), dtype=dtype),
            jnp.zeros((root_count, 6, 0), dtype=dtype),
        )
    bias = bias_in if has_bias else jnp.zeros((bodies, 6, columns), dtype=dtype)
    conv = conv_in if has_convective else None
    root_l = root_l_in if has_root_chol else None
    root_eff = root_eff_in if has_root_effort else None
    bias, proj_effort = _solve_block_reverse_pass(
        articulated,
        transform,
        subspace,
        projected,
        chol_l,
        widths,
        parent,
        child,
        effort,
        bias,
        conv,
        edges,
        max_d,
        columns,
    )
    body_accel, root_accel = _solve_block_free_roots(
        bias, free_roots, root_l, root_eff, bodies, columns, dtype
    )
    edge_accel = _solve_block_forward_pass(
        transform,
        subspace,
        projected,
        chol_l,
        widths,
        parent,
        child,
        proj_effort,
        body_accel,
        conv,
        edges,
        max_d,
        columns,
        dtype,
    )
    return edge_accel, root_accel


def _solve_blocks_roles(
    *,
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[_Role, ...]:
    world, index, placeholder = _Role.WORLD, _Role.INDEX, _Role.PLACEHOLDER
    return (
        world,
        world,
        world,
        index,
        world,
        world,
        index,
        index,
        world,
        world if has_bias else placeholder,
        world if has_convective else placeholder,
        world if has_root_chol else placeholder,
        world if has_root_effort else placeholder,
    )


def _solve_blocks_reference(
    articulated: Array,
    transform: Array,
    subspace: Array,
    widths: Array,
    projected: Array,
    chol_l: Array,
    parent: Array,
    child: Array,
    effort: Array,
    bias_in: Array,
    conv_in: Array,
    root_l_in: Array,
    root_eff_in: Array,
    *,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(
            _solve_blocks_world,
            free_roots=free_roots,
            has_bias=has_bias,
            has_convective=has_convective,
            has_root_chol=has_root_chol,
            has_root_effort=has_root_effort,
        ),
        _solve_blocks_roles(
            has_bias=has_bias,
            has_convective=has_convective,
            has_root_chol=has_root_chol,
            has_root_effort=has_root_effort,
        ),
        (
            articulated,
            transform,
            subspace,
            widths,
            projected,
            chol_l,
            parent,
            child,
            effort,
            bias_in,
            conv_in,
            root_l_in,
            root_eff_in,
        ),
    )


def _solve_blocks_abstract(
    articulated: ShapedArray,
    transform: ShapedArray,
    subspace: ShapedArray,
    widths: ShapedArray,
    projected: ShapedArray,
    chol_l: ShapedArray,
    parent: ShapedArray,
    child: ShapedArray,
    effort: ShapedArray,
    bias_in: ShapedArray,
    conv_in: ShapedArray,
    root_l_in: ShapedArray,
    root_eff_in: ShapedArray,
    *,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[ShapedArray, ShapedArray]:
    roles = _solve_blocks_roles(
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
    )
    worlds = _world_count(
        [
            articulated.shape,
            transform.shape,
            subspace.shape,
            widths.shape,
            projected.shape,
            chol_l.shape,
            parent.shape,
            child.shape,
            effort.shape,
            bias_in.shape,
            conv_in.shape,
            root_l_in.shape,
            root_eff_in.shape,
        ],
        roles,
    )
    edges = transform.shape[1]
    max_d = subspace.shape[3]
    columns = effort.shape[3]
    root_count = len(free_roots)
    dtype = articulated.dtype
    return (
        ShapedArray((worlds, edges, max_d, columns), dtype),
        ShapedArray((worlds, root_count, 6, columns), dtype),
    )


class _SolveBlockRefs(NamedTuple):
    art: ir.Value
    x: ir.Value
    s: ir.Value
    w: ir.Value
    u: ir.Value
    l: ir.Value
    p: ir.Value
    c: ir.Value
    eff: ir.Value
    bias_in: ir.Value | None
    conv: ir.Value | None
    rl: ir.Value | None
    reff: ir.Value | None
    edge_acc: ir.Value
    bias_ws: ir.Value
    acc_ws: ir.Value
    peff_ws: ir.Value
    root_acc: ir.Value | None


def _emit_solve_block_reverse_edge(
    emit: _Emitter,
    tile: ir.Value,
    warp_lane: ir.Value,
    col: ir.Value,
    step: ir.Value,
    refs: _SolveBlockRefs,
    layout: _BlockIndexLayout,
    /,
) -> None:
    """Emit one reverse-pass block-ABA bias-force elimination edge."""
    spans = layout.spans
    bodies, edges, max_d = layout.bodies, layout.edges, layout.max_d
    edge = emit.reversed_edge(step, edges)
    raw_w = _aosoa_load(
        emit, refs.w, (not layout.widths_shared) and spans[3], tile, warp_lane, edge
    )
    raw_p = _aosoa_load(
        emit, refs.p, (not layout.parents_shared) and spans[6], tile, warp_lane, edge
    )
    raw_c = _aosoa_load(
        emit, refs.c, (not layout.children_shared) and spans[7], tile, warp_lane, edge
    )
    c_idx = emit.gather_index(raw_c, bodies)
    p_idx, p_in = emit.scatter_index(raw_p, bodies)
    active = _emit_active_dof_mask(emit, raw_w, max_d)
    c_bias = [emit.load(refs.bias_ws, tile, c_idx, k, col, warp_lane) for k in range(6)]
    sub = _emit_load_masked_6xd(
        emit, refs.s, spans[2], tile, warp_lane, edge, active, max_d
    )
    u_mat = _emit_load_masked_6xd(
        emit, refs.u, spans[4], tile, warp_lane, edge, active, max_d
    )
    l_mat = _emit_load_aosoa_mat(
        emit, refs.l, spans[5], tile, warp_lane, edge, max_d, max_d
    )
    u_e = [
        emit.select(
            active[d],
            emit.sub(
                _aosoa_load(emit, refs.eff, spans[8], tile, warp_lane, edge, d, col),
                emit.dot([sub[k][d] for k in range(6)], c_bias),
            ),
            emit.zero,
        )
        for d in range(max_d)
    ]
    for d in range(max_d):
        emit.store(u_e[d], refs.peff_ws, tile, edge, d, col, warp_lane)
    d_inv_u_raw = _emit_cholesky_solve_small(emit, l_mat, u_e, max_d)
    d_inv_u = [emit.select(active[d], d_inv_u_raw[d], emit.zero) for d in range(max_d)]
    red_b = [emit.add(c_bias[k], emit.dot(u_mat[k], d_inv_u)) for k in range(6)]
    if refs.conv is not None:
        c_vec = [
            _aosoa_load(emit, refs.conv, spans[10], tile, warp_lane, edge, k, col)
            for k in range(6)
        ]
        ut_c = [
            emit.select(
                active[d],
                emit.dot([u_mat[k][d] for k in range(6)], c_vec),
                emit.zero,
            )
            for d in range(max_d)
        ]
        d_inv_utc_raw = _emit_cholesky_solve_small(emit, l_mat, ut_c, max_d)
        d_inv_utc = [
            emit.select(active[d], d_inv_utc_raw[d], emit.zero) for d in range(max_d)
        ]
        ia_c = [
            emit.dot(
                [
                    _aosoa_load(emit, refs.art, spans[0], tile, warp_lane, c_idx, k, j)
                    for j in range(6)
                ],
                c_vec,
            )
            for k in range(6)
        ]
        red_b = [
            emit.sub(emit.add(red_b[k], ia_c[k]), emit.dot(u_mat[k], d_inv_utc))
            for k in range(6)
        ]
    x_mat = _emit_load_aosoa_mat(emit, refs.x, spans[1], tile, warp_lane, edge, 6, 6)
    p_add = _transposed_action(emit, x_mat, red_b)
    with emit.when(p_in):
        for k in range(6):
            old = emit.load(refs.bias_ws, tile, p_idx, k, col, warp_lane)
            emit.store(
                emit.add(old, p_add[k]), refs.bias_ws, tile, p_idx, k, col, warp_lane
            )


def _emit_solve_block_roots(
    emit: _Emitter,
    tile: ir.Value,
    warp_lane: ir.Value,
    col: ir.Value,
    refs: _SolveBlockRefs,
    spans: tuple[bool, ...],
    free_roots: tuple[int, ...],
    /,
) -> None:
    """Emit 6x6 free-root acceleration solves from accumulated root biases."""
    if refs.rl is None or refs.root_acc is None:
        return
    for r_slot, root_body in enumerate(free_roots):
        rl_mat = [
            [
                _aosoa_load(emit, refs.rl, spans[11], tile, warp_lane, r_slot, i, j)
                for j in range(6)
            ]
            for i in range(6)
        ]
        r_rhs = [
            emit.sub(
                _aosoa_load(emit, refs.reff, spans[12], tile, warp_lane, r_slot, k, col)
                if refs.reff is not None
                else emit.zero,
                emit.load(refs.bias_ws, tile, root_body, k, col, warp_lane),
            )
            for k in range(6)
        ]
        r_acc = _emit_cholesky_solve_small(emit, rl_mat, r_rhs, 6)
        for k in range(6):
            emit.store(r_acc[k], refs.acc_ws, tile, root_body, k, col, warp_lane)
            emit.store(r_acc[k], refs.root_acc, tile, r_slot, k, col, warp_lane)


def _emit_solve_block_forward_edge(
    emit: _Emitter,
    tile: ir.Value,
    warp_lane: ir.Value,
    col: ir.Value,
    edge: ir.Value,
    refs: _SolveBlockRefs,
    layout: _BlockIndexLayout,
    /,
) -> None:
    """Emit one forward-pass block-ABA acceleration back-substitution edge."""
    spans = layout.spans
    bodies, max_d = layout.bodies, layout.max_d
    raw_w = _aosoa_load(
        emit, refs.w, (not layout.widths_shared) and spans[3], tile, warp_lane, edge
    )
    raw_p = _aosoa_load(
        emit, refs.p, (not layout.parents_shared) and spans[6], tile, warp_lane, edge
    )
    raw_c = _aosoa_load(
        emit, refs.c, (not layout.children_shared) and spans[7], tile, warp_lane, edge
    )
    p_idx = emit.gather_index(raw_p, bodies)
    c_idx, c_in = emit.scatter_index(raw_c, bodies)
    active = _emit_active_dof_mask(emit, raw_w, max_d)
    p_acc = [emit.load(refs.acc_ws, tile, p_idx, k, col, warp_lane) for k in range(6)]
    x_mat = _emit_load_aosoa_mat(emit, refs.x, spans[1], tile, warp_lane, edge, 6, 6)
    base = [emit.dot(x_mat[k], p_acc) for k in range(6)]
    if refs.conv is not None:
        base = [
            emit.add(
                base[k],
                _aosoa_load(emit, refs.conv, spans[10], tile, warp_lane, edge, k, col),
            )
            for k in range(6)
        ]
    sub = _emit_load_masked_6xd(
        emit, refs.s, spans[2], tile, warp_lane, edge, active, max_d
    )
    u_mat = _emit_load_masked_6xd(
        emit, refs.u, spans[4], tile, warp_lane, edge, active, max_d
    )
    l_mat = _emit_load_aosoa_mat(
        emit, refs.l, spans[5], tile, warp_lane, edge, max_d, max_d
    )
    rhs_e = [
        emit.select(
            active[d],
            emit.sub(
                emit.load(refs.peff_ws, tile, edge, d, col, warp_lane),
                emit.dot([u_mat[k][d] for k in range(6)], base),
            ),
            emit.zero,
        )
        for d in range(max_d)
    ]
    qdd_raw = _emit_cholesky_solve_small(emit, l_mat, rhs_e, max_d)
    qdd = [emit.select(active[d], qdd_raw[d], emit.zero) for d in range(max_d)]
    c_acc = [emit.add(base[k], emit.dot(sub[k], qdd)) for k in range(6)]
    with emit.when(c_in):
        for k in range(6):
            emit.store(c_acc[k], refs.acc_ws, tile, c_idx, k, col, warp_lane)
    for d in range(max_d):
        emit.store(qdd[d], refs.edge_acc, tile, edge, d, col, warp_lane)


def _collect_solve_block_optional_ops(
    bias_in: Array,
    conv_in: Array,
    root_l_in: Array,
    root_eff_in: Array,
    *,
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
    root_count: int,
) -> list[tuple[int, Array]]:
    """Return ``(operand_index, array)`` pairs for active optional block-solve inputs."""
    active: list[tuple[int, Array]] = []
    if has_bias:
        active.append((9, bias_in))
    if has_convective:
        active.append((10, conv_in))
    if has_root_chol and root_count > 0:
        active.append((11, root_l_in))
    if has_root_effort and root_count > 0:
        active.append((12, root_eff_in))
    return active


def _solve_blocks_native(
    articulated: Array,
    transform: Array,
    subspace: Array,
    widths: Array,
    projected: Array,
    chol_l: Array,
    parent: Array,
    child: Array,
    effort: Array,
    bias_in: Array,
    conv_in: Array,
    root_l_in: Array,
    root_eff_in: Array,
    *,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[Array, ...]:
    operands = (
        articulated,
        transform,
        subspace,
        widths,
        projected,
        chol_l,
        parent,
        child,
        effort,
        bias_in,
        conv_in,
        root_l_in,
        root_eff_in,
    )
    roles = _solve_blocks_roles(
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
    )
    worlds = _world_count([op.shape for op in operands], roles)
    bodies = articulated.shape[1]
    edges = transform.shape[1]
    max_d = subspace.shape[3]
    columns = effort.shape[3]
    root_count = len(free_roots)
    dtype = np.dtype(articulated.dtype)
    optional_ops = _collect_solve_block_optional_ops(
        bias_in,
        conv_in,
        root_l_in,
        root_eff_in,
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
        root_count=root_count,
    )
    floating = [
        articulated,
        transform,
        subspace,
        projected,
        chol_l,
        effort,
        *(op for _, op in optional_ops),
    ]
    world_tiles = (worlds + _WARP_SIZE - 1) // _WARP_SIZE
    padded_worlds = world_tiles * _WARP_SIZE
    if not _admitted(
        floating=floating,
        indices=(widths, parent, child),
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=padded_worlds * columns,
        columns=columns,
        buffers=(
            padded_worlds * bodies * 6 * columns,
            padded_worlds * edges * max_d * columns,
            padded_worlds * bodies * 36,
        ),
    ):
        return _solve_blocks_reference(
            *operands,
            free_roots=free_roots,
            has_bias=has_bias,
            has_convective=has_convective,
            has_root_chol=has_root_chol,
            has_root_effort=has_root_effort,
        )
    spans = _spans_worlds(operands, roles, worlds)
    widths_shared = widths.ndim == 1
    parents_shared = parent.ndim == 1
    children_shared = child.ndim == 1
    layout = _BlockIndexLayout(
        spans=spans,
        widths_shared=widths_shared,
        parents_shared=parents_shared,
        children_shared=children_shared,
        bodies=bodies,
        edges=edges,
        max_d=max_d,
    )
    kernel_ops: list[Array] = [
        _pack_world_aosoa(articulated, spans[0]),
        _pack_world_aosoa(transform, spans[1]),
        _pack_world_aosoa(subspace, spans[2]),
        widths if widths_shared else _pack_world_aosoa(widths, spans[3]),
        _pack_world_aosoa(projected, spans[4]),
        _pack_world_aosoa(chol_l, spans[5]),
        parent if parents_shared else _pack_world_aosoa(parent, spans[6]),
        child if children_shared else _pack_world_aosoa(child, spans[7]),
        _pack_world_aosoa(effort, spans[8]),
        *(_pack_world_aosoa(op, spans[slot]) for slot, op in optional_ops),
    ]

    def body(
        emit: _Emitter,
        tile: ir.Value,
        warp_lane: ir.Value,
        col: ir.Value,
        refs: tuple[ir.Value, ...],
    ) -> None:
        it = iter(refs)
        s_refs = _SolveBlockRefs(
            art=next(it),
            x=next(it),
            s=next(it),
            w=next(it),
            u=next(it),
            l=next(it),
            p=next(it),
            c=next(it),
            eff=next(it),
            bias_in=next(it) if has_bias else None,
            conv=next(it) if has_convective else None,
            rl=next(it) if (has_root_chol and root_count > 0) else None,
            reff=next(it) if (has_root_effort and root_count > 0) else None,
            edge_acc=next(it),
            bias_ws=next(it),
            acc_ws=next(it),
            peff_ws=next(it),
            root_acc=next(it) if root_count > 0 else None,
        )

        @emit.loop(bodies)
        def _(b_idx: ir.Value) -> None:
            for k in range(6):
                b_val = (
                    _aosoa_load(
                        emit, s_refs.bias_in, spans[9], tile, warp_lane, b_idx, k, col
                    )
                    if s_refs.bias_in is not None
                    else emit.zero
                )
                emit.store(b_val, s_refs.bias_ws, tile, b_idx, k, col, warp_lane)
                emit.store(emit.zero, s_refs.acc_ws, tile, b_idx, k, col, warp_lane)

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            _emit_solve_block_reverse_edge(
                emit, tile, warp_lane, col, step, s_refs, layout
            )

        if root_count > 0:
            _emit_solve_block_roots(emit, tile, warp_lane, col, s_refs, spans, free_roots)

        @emit.loop(edges)
        def _(edge: ir.Value) -> None:
            _emit_solve_block_forward_edge(
                emit, tile, warp_lane, col, edge, s_refs, layout
            )

    out_specs: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((world_tiles, edges, max_d, columns, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, bodies, 6, columns, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, bodies, 6, columns, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, edges, max_d, columns, _WARP_SIZE), dtype),
    ]
    if root_count > 0:
        out_specs.append(
            jax.ShapeDtypeStruct((world_tiles, root_count, 6, columns, _WARP_SIZE), dtype)
        )
    itemsize = dtype.itemsize
    launched = _launch_aosoa(
        body,
        kernel_ops,
        tuple(out_specs),
        dtype=dtype,
        index_dtype=np.dtype(parent.dtype),
        worlds=worlds,
        columns=columns,
        flops=worlds * columns * (edges * 420 + root_count * 120),
        bytes_accessed=padded_worlds * columns * itemsize * (bodies * 24 + edges * 48),
    )
    edge_out = unpack_aosoa_warp(launched[0], worlds)
    root_out = (
        unpack_aosoa_warp(launched[4], worlds)
        if root_count > 0
        else jnp.zeros((worlds, 0, 6, columns), dtype=dtype)
    )
    return edge_out, root_out


def _reduce_blocks_world(
    transform: Array,
    subspace: Array,
    widths: Array,
    parent: Array,
    child: Array,
    force: Array,
    /,
    *,
    free_roots: tuple[int, ...],
) -> tuple[Array, Array]:
    """Single-world reference reverse block wrench reduction."""

    edges = transform.shape[0]
    max_d = subspace.shape[2]
    columns = force.shape[2]
    widths = jnp.asarray(widths)
    parent = jnp.asarray(parent)
    child = jnp.asarray(child)
    root_count = len(free_roots)
    effort_dtype = jnp.result_type(subspace, force)
    if columns == 0:
        return (
            jnp.zeros((edges, max_d, 0), dtype=effort_dtype),
            jnp.zeros((root_count, 6, 0), dtype=force.dtype),
        )
    edge_effort = jnp.zeros((edges, max_d, columns), dtype=effort_dtype)
    if edges > 0:
        type _ReduceBlockCarry = tuple[Array, Array]

        def reverse_edge(index: Array, carry: _ReduceBlockCarry) -> _ReduceBlockCarry:
            force_, effort_ = carry
            edge = edges - 1 - index
            active = jnp.arange(max_d, dtype=widths.dtype) < widths[edge]
            sub = jnp.where(
                active[None, :], subspace[edge], jnp.asarray(0.0, dtype=subspace.dtype)
            )
            child_force = force_[child[edge]]
            effort_ = effort_.at[edge].set((sub.T @ child_force).astype(effort_.dtype))
            force_ = _add_to_carry(force_, parent[edge], transform[edge].T @ child_force)
            return force_, effort_

        force, edge_effort = jax.lax.fori_loop(
            0, edges, reverse_edge, (force, edge_effort)
        )
    if root_count == 0:
        root_wrenches = jnp.zeros((0, 6, columns), dtype=force.dtype)
    else:
        root_wrenches = force[jnp.asarray(free_roots, dtype=jnp.int32)]
    return edge_effort, root_wrenches


_REDUCE_BLOCKS_ROLES = (
    _Role.WORLD,
    _Role.WORLD,
    _Role.INDEX,
    _Role.INDEX,
    _Role.INDEX,
    _Role.WORLD,
)


def _reduce_blocks_reference(
    transform: Array,
    subspace: Array,
    widths: Array,
    parent: Array,
    child: Array,
    force: Array,
    *,
    free_roots: tuple[int, ...],
) -> tuple[Array, ...]:
    return _map_worlds(
        partial(_reduce_blocks_world, free_roots=free_roots),
        _REDUCE_BLOCKS_ROLES,
        (transform, subspace, widths, parent, child, force),
    )


def _reduce_blocks_abstract(
    transform: ShapedArray,
    subspace: ShapedArray,
    widths: ShapedArray,
    parent: ShapedArray,
    child: ShapedArray,
    force: ShapedArray,
    *,
    free_roots: tuple[int, ...],
) -> tuple[ShapedArray, ShapedArray]:
    worlds = _world_count(
        [
            transform.shape,
            subspace.shape,
            widths.shape,
            parent.shape,
            child.shape,
            force.shape,
        ],
        _REDUCE_BLOCKS_ROLES,
    )
    edges = transform.shape[1]
    max_d = subspace.shape[3]
    columns = force.shape[3]
    effort_dtype = np.result_type(subspace.dtype, force.dtype)
    return (
        ShapedArray((worlds, edges, max_d, columns), effort_dtype),
        ShapedArray((worlds, len(free_roots), 6, columns), force.dtype),
    )


def _reduce_blocks_native(
    transform: Array,
    subspace: Array,
    widths: Array,
    parent: Array,
    child: Array,
    force: Array,
    *,
    free_roots: tuple[int, ...],
) -> tuple[Array, ...]:
    operands = (transform, subspace, widths, parent, child, force)
    worlds = _world_count([op.shape for op in operands], _REDUCE_BLOCKS_ROLES)
    bodies = force.shape[1]
    edges = transform.shape[1]
    max_d = subspace.shape[3]
    columns = force.shape[3]
    root_count = len(free_roots)
    dtype = np.dtype(force.dtype)
    world_tiles = (worlds + _WARP_SIZE - 1) // _WARP_SIZE
    padded_worlds = world_tiles * _WARP_SIZE
    if not _admitted(
        floating=(transform, subspace, force),
        indices=(widths, parent, child),
        worlds=worlds,
        bodies=bodies,
        edges=edges,
        lanes=padded_worlds * columns,
        columns=columns,
        buffers=(
            padded_worlds * bodies * 6 * columns,
            padded_worlds * edges * max_d * columns,
        ),
    ):
        return _reduce_blocks_reference(*operands, free_roots=free_roots)
    spans = _spans_worlds(operands, _REDUCE_BLOCKS_ROLES, worlds)
    widths_shared = widths.ndim == 1
    parents_shared = parent.ndim == 1
    children_shared = child.ndim == 1
    kernel_ops = (
        _pack_world_aosoa(transform, spans[0]),
        _pack_world_aosoa(subspace, spans[1]),
        widths if widths_shared else _pack_world_aosoa(widths, spans[2]),
        parent if parents_shared else _pack_world_aosoa(parent, spans[3]),
        child if children_shared else _pack_world_aosoa(child, spans[4]),
        _pack_world_aosoa(force, spans[5]),
    )

    def body(
        emit: _Emitter,
        tile: ir.Value,
        warp_lane: ir.Value,
        col: ir.Value,
        refs: tuple[ir.Value, ...],
    ) -> None:
        x_ref, s_ref, w_ref, p_ref, c_ref, f_in_ref = refs[:6]
        eff_out_ref = refs[6]
        f_ws_ref = refs[7]
        root_out_ref = refs[8] if root_count > 0 else None

        @emit.loop(bodies)
        def _(b_idx: ir.Value) -> None:
            for k in range(6):
                val = _aosoa_load(
                    emit, f_in_ref, spans[5], tile, warp_lane, b_idx, k, col
                )
                emit.store(val, f_ws_ref, tile, b_idx, k, col, warp_lane)

        @emit.loop(edges)
        def _(step: ir.Value) -> None:
            edge = emit.reversed_edge(step, edges)
            raw_w = _aosoa_load(
                emit, w_ref, (not widths_shared) and spans[2], tile, warp_lane, edge
            )
            raw_p = _aosoa_load(
                emit, p_ref, (not parents_shared) and spans[3], tile, warp_lane, edge
            )
            raw_c = _aosoa_load(
                emit, c_ref, (not children_shared) and spans[4], tile, warp_lane, edge
            )
            c_idx = emit.gather_index(raw_c, bodies)
            p_idx, p_in = emit.scatter_index(raw_p, bodies)
            active = [
                emit.int_lt(emit._mgpu.c(d, emit.integer), raw_w) for d in range(max_d)
            ]
            c_force = [
                emit.load(f_ws_ref, tile, c_idx, k, col, warp_lane) for k in range(6)
            ]
            for d in range(max_d):
                s_col = [
                    emit.select(
                        active[d],
                        _aosoa_load(emit, s_ref, spans[1], tile, warp_lane, edge, k, d),
                        emit.zero,
                    )
                    for k in range(6)
                ]
                emit.store(
                    emit.dot(s_col, c_force), eff_out_ref, tile, edge, d, col, warp_lane
                )
            x_mat = [
                [
                    _aosoa_load(emit, x_ref, spans[0], tile, warp_lane, edge, r, c)
                    for c in range(6)
                ]
                for r in range(6)
            ]
            p_add = _transposed_action(emit, x_mat, c_force)
            with emit.when(p_in):
                for k in range(6):
                    old = emit.load(f_ws_ref, tile, p_idx, k, col, warp_lane)
                    emit.store(
                        emit.add(old, p_add[k]), f_ws_ref, tile, p_idx, k, col, warp_lane
                    )

        if root_count > 0 and root_out_ref is not None:
            for r_slot, root_body in enumerate(free_roots):
                for k in range(6):
                    val = emit.load(f_ws_ref, tile, root_body, k, col, warp_lane)
                    emit.store(val, root_out_ref, tile, r_slot, k, col, warp_lane)

    out_specs: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((world_tiles, edges, max_d, columns, _WARP_SIZE), dtype),
        jax.ShapeDtypeStruct((world_tiles, bodies, 6, columns, _WARP_SIZE), dtype),
    ]
    if root_count > 0:
        out_specs.append(
            jax.ShapeDtypeStruct((world_tiles, root_count, 6, columns, _WARP_SIZE), dtype)
        )
    itemsize = dtype.itemsize
    launched = _launch_aosoa(
        body,
        kernel_ops,
        tuple(out_specs),
        dtype=dtype,
        index_dtype=np.dtype(parent.dtype),
        worlds=worlds,
        columns=columns,
        flops=worlds * columns * edges * 120,
        bytes_accessed=padded_worlds * columns * itemsize * (bodies * 12 + edges * 42),
    )
    eff_out = unpack_aosoa_warp(launched[0], worlds)
    root_out = (
        unpack_aosoa_warp(launched[2], worlds)
        if root_count > 0
        else jnp.zeros((worlds, 0, 6, columns), dtype=dtype)
    )
    return eff_out, root_out


_factor_blocks_p = _primitive(
    "phydrax_articulated_factor_blocks",
    _factor_blocks_abstract,
    _factor_blocks_reference,
    _factor_blocks_native,
)
_solve_blocks_p = _primitive(
    "phydrax_articulated_solve_blocks",
    _solve_blocks_abstract,
    _solve_blocks_reference,
    _solve_blocks_native,
)
_reduce_blocks_p = _primitive(
    "phydrax_articulated_reduce_blocks",
    _reduce_blocks_abstract,
    _reduce_blocks_reference,
    _reduce_blocks_native,
)


def _factor_blocks_jvp(
    primals: tuple[Array, ...],
    tangents: tuple[Tangent, ...],
    *,
    free_roots: tuple[int, ...],
    has_diagonal: bool,
    has_root_diagonal: bool,
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    return _reference_jvp(
        _factor_blocks_p,
        _factor_blocks_reference,
        _factor_blocks_roles(
            has_diagonal=has_diagonal, has_root_diagonal=has_root_diagonal
        ),
        primals,
        tangents,
        free_roots=free_roots,
        has_diagonal=has_diagonal,
        has_root_diagonal=has_root_diagonal,
    )


def _factor_blocks_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    *,
    free_roots: tuple[int, ...],
    has_diagonal: bool,
    has_root_diagonal: bool,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    return _world_batch(
        _factor_blocks_p,
        _factor_blocks_reference,
        _factor_blocks_roles(
            has_diagonal=has_diagonal, has_root_diagonal=has_root_diagonal
        ),
        operands,
        axes,
        free_roots=free_roots,
        has_diagonal=has_diagonal,
        has_root_diagonal=has_root_diagonal,
    )


def _solve_blocks_jvp(
    primals: tuple[Array, ...],
    tangents: tuple[Tangent, ...],
    *,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    return _reference_jvp(
        _solve_blocks_p,
        _solve_blocks_reference,
        _solve_blocks_roles(
            has_bias=has_bias,
            has_convective=has_convective,
            has_root_chol=has_root_chol,
            has_root_effort=has_root_effort,
        ),
        primals,
        tangents,
        free_roots=free_roots,
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
    )


def _solve_blocks_transpose(
    cotangents: Sequence[Tangent],
    *operands: Primal,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[Tangent | None, ...]:
    linear = frozenset(
        (8,)
        + ((9,) if has_bias else ())
        + ((10,) if has_convective else ())
        + ((12,) if has_root_effort else ())
    )
    return _reference_multi_transpose(
        _solve_blocks_reference,
        linear,
        cotangents,
        operands,
        free_roots=free_roots,
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
    )


def _solve_blocks_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    *,
    free_roots: tuple[int, ...],
    has_bias: bool,
    has_convective: bool,
    has_root_chol: bool,
    has_root_effort: bool,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    return _world_batch(
        _solve_blocks_p,
        _solve_blocks_reference,
        _solve_blocks_roles(
            has_bias=has_bias,
            has_convective=has_convective,
            has_root_chol=has_root_chol,
            has_root_effort=has_root_effort,
        ),
        operands,
        axes,
        free_roots=free_roots,
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
    )


def _reduce_blocks_jvp(
    primals: tuple[Array, ...],
    tangents: tuple[Tangent, ...],
    *,
    free_roots: tuple[int, ...],
) -> tuple[tuple[Array, ...], tuple[Tangent, ...]]:
    return _reference_jvp(
        _reduce_blocks_p,
        _reduce_blocks_reference,
        _REDUCE_BLOCKS_ROLES,
        primals,
        tangents,
        free_roots=free_roots,
    )


def _reduce_blocks_transpose(
    cotangents: Sequence[Tangent],
    *operands: Primal,
    free_roots: tuple[int, ...],
) -> tuple[Tangent | None, ...]:
    return _reference_multi_transpose(
        _reduce_blocks_reference,
        frozenset((5,)),
        cotangents,
        operands,
        free_roots=free_roots,
    )


def _reduce_blocks_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    *,
    free_roots: tuple[int, ...],
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    return _world_batch(
        _reduce_blocks_p,
        _reduce_blocks_reference,
        _REDUCE_BLOCKS_ROLES,
        operands,
        axes,
        free_roots=free_roots,
    )


ad.primitive_jvps[_factor_blocks_p] = _factor_blocks_jvp
batching.primitive_batchers[_factor_blocks_p] = _factor_blocks_batch
ad.primitive_jvps[_solve_blocks_p] = _solve_blocks_jvp
ad.primitive_transposes[_solve_blocks_p] = _solve_blocks_transpose
batching.primitive_batchers[_solve_blocks_p] = _solve_blocks_batch
ad.primitive_jvps[_reduce_blocks_p] = _reduce_blocks_jvp
ad.primitive_transposes[_reduce_blocks_p] = _reduce_blocks_transpose
batching.primitive_batchers[_reduce_blocks_p] = _reduce_blocks_batch


def factor_articulated_inertia_blocks(
    spatial_inertia: ArrayLike,
    transforms: ArrayLike,
    subspaces: ArrayLike,
    dof_widths: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    /,
    *,
    diagonal_augmentation: ArrayLike | None = None,
    free_root_indices: Sequence[int] = (),
    free_root_diagonal: ArrayLike | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Factor a multi-DOF/floating-base articulated forest by block Cholesky ABA.

    Returns ``(articulated_inertia, projected_U, block_pivots_D, block_cholesky_L,
    pivot_scales, edge_positive, root_cholesky_L, root_positive)``.
    """

    spatial = _array(spatial_inertia, "spatial_inertia")
    if spatial.ndim != 3 or spatial.shape[1:] != (6, 6):
        raise ValueError("spatial_inertia must have shape (body, 6, 6).")
    transform = _array(transforms, "transforms")
    subspace = _array(subspaces, "subspaces")
    widths, parent, child, edges, max_d = _validate_block_geometry(
        transform, subspace, dof_widths, parents, children
    )
    bodies = spatial.shape[0]
    free_roots = _validate_free_roots(free_root_indices, bodies)
    edge_dtype = jnp.result_type(spatial, transform, subspace)
    has_diagonal = diagonal_augmentation is not None
    placeholder_edge = jnp.zeros((), dtype=edge_dtype)
    if diagonal_augmentation is None:
        aug_op = placeholder_edge
    else:
        aug = _array(diagonal_augmentation, "diagonal_augmentation")
        if aug.shape != (edges, max_d):
            raise ValueError(f"diagonal_augmentation must have shape ({edges}, {max_d}).")
        aug_op = aug[None]
    root_count = len(free_roots)
    has_root_diagonal = free_root_diagonal is not None
    placeholder_root = jnp.zeros((), dtype=spatial.dtype)
    if free_root_diagonal is None:
        root_diag_op = placeholder_root
    else:
        root_diag = _array(free_root_diagonal, "free_root_diagonal")
        if root_diag.shape != (root_count, 6):
            raise ValueError(f"free_root_diagonal must have shape ({root_count}, 6).")
        root_diag_op = root_diag[None]
    (
        articulated,
        projected,
        pivots_d,
        chol_l,
        scales,
        edge_positive,
        root_chol_l,
        root_positive,
    ) = _factor_blocks_p.bind(
        spatial[None],
        transform[None],
        subspace[None],
        widths,
        parent,
        child,
        aug_op,
        root_diag_op,
        free_roots=free_roots,
        has_diagonal=has_diagonal,
        has_root_diagonal=has_root_diagonal,
    )
    return (
        articulated[0],
        projected[0],
        pivots_d[0],
        chol_l[0],
        scales[0],
        edge_positive[0],
        root_chol_l[0],
        root_positive[0],
    )


def _optional_shaped_array(
    value: ArrayLike | None,
    expected_shape: tuple[int, ...],
    name: str,
    /,
) -> Array | None:
    if value is None:
        return None
    array = _array(value, name)
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}.")
    return array


def _validate_optional_block_solve_arrays(
    bodies: int,
    edges: int,
    columns: int,
    root_count: int,
    body_bias: ArrayLike | None,
    edge_convective: ArrayLike | None,
    root_cholesky_l: ArrayLike | None,
    free_root_effort: ArrayLike | None,
    /,
) -> tuple[Array | None, Array | None, Array | None, Array | None]:
    bias = _optional_shaped_array(body_bias, (bodies, 6, columns), "body_bias")
    conv = _optional_shaped_array(edge_convective, (edges, 6, columns), "edge_convective")
    root_l = (
        None if root_cholesky_l is None else _array(root_cholesky_l, "root_cholesky_L")
    )
    if root_count > 0:
        if root_l is None or root_l.shape != (root_count, 6, 6):
            raise ValueError(f"root_cholesky_L must have shape ({root_count}, 6, 6).")
    elif root_l is not None and root_l.shape != (0, 6, 6):
        raise ValueError("root_cholesky_L must have shape (0, 6, 6) when no free roots.")
    root_eff = _optional_shaped_array(
        free_root_effort, (root_count, 6, columns), "free_root_effort"
    )
    return bias, conv, root_l, root_eff


def _validate_block_solve_inputs(
    articulated: Array,
    transforms: Array,
    subspaces: Array,
    dof_widths: ArrayLike,
    projected_u: Array,
    block_cholesky_l: Array,
    parents: ArrayLike,
    children: ArrayLike,
    edge_effort: Array,
    body_bias: ArrayLike | None,
    edge_convective: ArrayLike | None,
    free_root_indices: Sequence[int],
    root_cholesky_l: ArrayLike | None,
    free_root_effort: ArrayLike | None,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    int,
    int,
    int,
    tuple[int, ...],
    Array | None,
    Array | None,
    Array | None,
    Array | None,
]:
    if articulated.ndim != 3 or articulated.shape[1:] != (6, 6):
        raise ValueError("articulated_inertia must have shape (body, 6, 6).")
    widths, parent, child, edges, max_d = _validate_block_geometry(
        transforms, subspaces, dof_widths, parents, children
    )
    bodies = articulated.shape[0]
    free_roots = _validate_free_roots(free_root_indices, bodies)
    if projected_u.shape != (edges, 6, max_d):
        raise ValueError(f"projected_U must have shape ({edges}, 6, {max_d}).")
    if block_cholesky_l.shape != (edges, max_d, max_d):
        raise ValueError(f"block_cholesky_L must have shape ({edges}, {max_d}, {max_d}).")
    if edge_effort.ndim != 3 or edge_effort.shape[:2] != (edges, max_d):
        raise ValueError(f"edge_effort must have shape ({edges}, {max_d}, column).")
    columns = edge_effort.shape[2]
    bias, conv, root_l, root_eff = _validate_optional_block_solve_arrays(
        bodies,
        edges,
        columns,
        len(free_roots),
        body_bias,
        edge_convective,
        root_cholesky_l,
        free_root_effort,
    )
    return (
        widths,
        parent,
        child,
        edges,
        max_d,
        columns,
        free_roots,
        bias,
        conv,
        root_l,
        root_eff,
    )


def _solve_block_reverse_pass(
    articulated: Array,
    transform: Array,
    subspace: Array,
    projected: Array,
    chol_l: Array,
    widths: Array,
    parent: Array,
    child: Array,
    effort: Array,
    bias: Array,
    conv: Array | None,
    edges: int,
    max_d: int,
    columns: int,
    /,
) -> tuple[Array, Array]:
    dtype = articulated.dtype
    proj_effort = jnp.zeros((edges, max_d, columns), dtype=dtype)
    if edges == 0:
        return bias, proj_effort
    type _RevCarry = tuple[Array, Array]

    def reverse_edge(index: Array, carry: _RevCarry) -> _RevCarry:
        bias_, eff_ = carry
        edge = edges - 1 - index
        active = jnp.arange(max_d, dtype=widths.dtype) < widths[edge]
        sub = jnp.where(
            active[None, :], subspace[edge], jnp.asarray(0.0, dtype=subspace.dtype)
        )
        u_col = jnp.where(
            active[None, :], projected[edge], jnp.asarray(0.0, dtype=projected.dtype)
        )
        child_bias = bias_[child[edge]]
        u_e = jnp.where(
            active[:, None],
            effort[edge] - sub.T @ child_bias,
            jnp.asarray(0.0, dtype=dtype),
        )
        d_inv_u = jnp.where(
            active[:, None],
            _cholesky_solve_small(chol_l[edge], u_e),
            jnp.asarray(0.0, dtype=dtype),
        )
        reduced_bias = child_bias + u_col @ d_inv_u
        if conv is not None:
            c_e = conv[edge]
            ut_c = jnp.where(
                active[:, None], u_col.T @ c_e, jnp.asarray(0.0, dtype=dtype)
            )
            d_inv_utc = jnp.where(
                active[:, None],
                _cholesky_solve_small(chol_l[edge], ut_c),
                jnp.asarray(0.0, dtype=dtype),
            )
            reduced_bias = (
                reduced_bias + articulated[child[edge]] @ c_e - u_col @ d_inv_utc
            )
        bias_ = _add_to_carry(bias_, parent[edge], transform[edge].T @ reduced_bias)
        return bias_, eff_.at[edge].set(u_e.astype(eff_.dtype))

    return jax.lax.fori_loop(0, edges, reverse_edge, (bias, proj_effort))


def _solve_block_free_roots(
    bias: Array,
    free_roots: tuple[int, ...],
    root_l: Array | None,
    root_eff_in: Array | None,
    bodies: int,
    columns: int,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array]:
    body_accel = jnp.zeros((bodies, 6, columns), dtype=dtype)
    root_count = len(free_roots)
    if root_count == 0:
        return body_accel, jnp.zeros((0, 6, columns), dtype=dtype)
    root_idx = jnp.asarray(free_roots, dtype=jnp.int32)
    root_eff = (
        jnp.zeros((root_count, 6, columns), dtype=dtype)
        if root_eff_in is None
        else root_eff_in
    )
    root_rhs = root_eff - bias[root_idx]
    if root_l is None:
        raise ValueError(
            "root_cholesky_L is required when free_root_indices is nonempty."
        )
    root_accel = jax.vmap(_cholesky_solve_small)(root_l, root_rhs)
    body_accel = body_accel.at[root_idx].set(root_accel.astype(body_accel.dtype))
    return body_accel, root_accel


def _solve_block_forward_pass(
    transform: Array,
    subspace: Array,
    projected: Array,
    chol_l: Array,
    widths: Array,
    parent: Array,
    child: Array,
    proj_effort: Array,
    body_accel: Array,
    conv: Array | None,
    edges: int,
    max_d: int,
    columns: int,
    dtype: np.dtype,
    /,
) -> Array:
    edge_accel = jnp.zeros((edges, max_d, columns), dtype=dtype)
    if edges == 0:
        return edge_accel
    type _FwdCarry = tuple[Array, Array]

    def forward_edge(edge: Array, carry: _FwdCarry) -> _FwdCarry:
        accel_, edge_acc_ = carry
        active = jnp.arange(max_d, dtype=widths.dtype) < widths[edge]
        sub = jnp.where(
            active[None, :], subspace[edge], jnp.asarray(0.0, dtype=subspace.dtype)
        )
        u_col = jnp.where(
            active[None, :], projected[edge], jnp.asarray(0.0, dtype=projected.dtype)
        )
        base = transform[edge] @ accel_[parent[edge]]
        if conv is not None:
            base = base + conv[edge]
        rhs_e = jnp.where(
            active[:, None],
            proj_effort[edge] - u_col.T @ base,
            jnp.asarray(0.0, dtype=dtype),
        )
        qdd_e = jnp.where(
            active[:, None],
            _cholesky_solve_small(chol_l[edge], rhs_e),
            jnp.asarray(0.0, dtype=dtype),
        )
        child_acc = base + sub @ qdd_e
        accel_ = accel_.at[child[edge]].set(child_acc.astype(accel_.dtype))
        return accel_, edge_acc_.at[edge].set(qdd_e.astype(edge_acc_.dtype))

    _, edge_accel = jax.lax.fori_loop(0, edges, forward_edge, (body_accel, edge_accel))
    return edge_accel


def solve_articulated_factor_blocks(
    articulated_inertia: ArrayLike,
    transforms: ArrayLike,
    subspaces: ArrayLike,
    dof_widths: ArrayLike,
    projected_U: ArrayLike,
    block_cholesky_L: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    edge_effort: ArrayLike,
    /,
    *,
    body_bias: ArrayLike | None = None,
    edge_convective: ArrayLike | None = None,
    free_root_indices: Sequence[int] = (),
    root_cholesky_L: ArrayLike | None = None,
    free_root_effort: ArrayLike | None = None,
) -> tuple[Array, Array]:
    """Substitute ``(E, max_d, K)`` edge and ``(R_free, 6, K)`` free-root efforts."""

    articulated = _array(articulated_inertia, "articulated_inertia")
    transform = _array(transforms, "transforms")
    subspace = _array(subspaces, "subspaces")
    projected = _array(projected_U, "projected_U")
    chol_l = _array(block_cholesky_L, "block_cholesky_L")
    effort = _array(edge_effort, "edge_effort")
    (
        widths,
        parent,
        child,
        edges,
        max_d,
        columns,
        free_roots,
        bias_in,
        conv,
        root_l,
        root_eff_in,
    ) = _validate_block_solve_inputs(
        articulated,
        transform,
        subspace,
        dof_widths,
        projected,
        chol_l,
        parents,
        children,
        effort,
        body_bias,
        edge_convective,
        free_root_indices,
        root_cholesky_L,
        free_root_effort,
    )
    root_count = len(free_roots)
    dtype = np.dtype(articulated.dtype)
    if columns == 0:
        return (
            jnp.zeros((edges, max_d, 0), dtype=dtype),
            jnp.zeros((root_count, 6, 0), dtype=dtype),
        )
    placeholder = jnp.zeros((), dtype=dtype)
    has_bias = bias_in is not None
    has_convective = conv is not None
    has_root_chol = root_l is not None and root_count > 0
    has_root_effort = root_eff_in is not None and root_count > 0
    edge_accel, root_accel = _solve_blocks_p.bind(
        articulated[None],
        transform[None],
        subspace[None],
        widths,
        projected[None],
        chol_l[None],
        parent,
        child,
        effort[None],
        bias_in[None] if bias_in is not None else placeholder,
        conv[None] if conv is not None else placeholder,
        root_l[None] if (root_l is not None and root_count > 0) else placeholder,
        root_eff_in[None]
        if (root_eff_in is not None and root_count > 0)
        else placeholder,
        free_roots=free_roots,
        has_bias=has_bias,
        has_convective=has_convective,
        has_root_chol=has_root_chol,
        has_root_effort=has_root_effort,
    )
    return edge_accel[0], root_accel[0]


def reduce_articulated_forces_blocks(
    transforms: ArrayLike,
    subspaces: ArrayLike,
    dof_widths: ArrayLike,
    parents: ArrayLike,
    children: ArrayLike,
    body_force: ArrayLike,
    /,
    *,
    free_root_indices: Sequence[int] = (),
) -> tuple[Array, Array]:
    """Accumulate ``(C, 6, K)`` body wrenches into block edge and free-root efforts."""

    force = _array(body_force, "body_force")
    if force.ndim != 3 or force.shape[1] != 6:
        raise ValueError("body_force must have shape (body, 6, column).")
    transform = _array(transforms, "transforms")
    subspace = _array(subspaces, "subspaces")
    widths, parent, child, edges, max_d = _validate_block_geometry(
        transform, subspace, dof_widths, parents, children
    )
    bodies = force.shape[0]
    columns = force.shape[2]
    free_roots = _validate_free_roots(free_root_indices, bodies)
    root_count = len(free_roots)
    effort_dtype = jnp.result_type(subspace, force)
    if columns == 0:
        return (
            jnp.zeros((edges, max_d, 0), dtype=effort_dtype),
            jnp.zeros((root_count, 6, 0), dtype=force.dtype),
        )
    edge_effort, root_wrenches = _reduce_blocks_p.bind(
        transform[None],
        subspace[None],
        widths,
        parent,
        child,
        force[None],
        free_roots=free_roots,
    )
    return edge_effort[0], root_wrenches[0]


__all__ = [
    "factor_articulated_inertia",
    "factor_articulated_inertia_blocks",
    "pack_aosoa_warp",
    "reduce_articulated_forces",
    "reduce_articulated_forces_blocks",
    "solve_articulated_factor",
    "solve_articulated_factor_blocks",
    "unpack_aosoa_warp",
]
