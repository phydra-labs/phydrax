#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from phydrax.typing import PyTree


def validate_inexact_tree(
    tree: PyTree[Any],
    /,
    *,
    name: str,
    real: bool = False,
) -> PyTree[Array]:
    """Validate and canonicalize a nonempty PyTree of inexact JAX arrays."""
    leaves, treedef = jax.tree.flatten(tree)
    if not leaves:
        raise ValueError(f"{name} must contain at least one array leaf.")
    arrays = []
    for leaf in leaves:
        if not eqx.is_inexact_array(leaf):
            raise TypeError(f"Every {name} leaf must be an inexact JAX array.")
        array = jnp.asarray(leaf)
        if real and not jnp.issubdtype(array.dtype, jnp.floating):
            raise TypeError(f"Every {name} leaf must be real floating-point.")
        arrays.append(array)
    return jax.tree.unflatten(treedef, arrays)


def validate_real_inexact_tree(
    tree: PyTree[Any],
    /,
    *,
    name: str,
) -> PyTree[Array]:
    """Validate a nonempty PyTree of real floating-point JAX arrays."""
    return validate_inexact_tree(tree, name=name, real=True)


def tree_inner(left: PyTree[Any], right: PyTree[Any], /) -> Array:
    """Return the real Euclidean pairing of two congruent array PyTrees."""
    products = jax.tree.leaves(
        jax.tree.map(lambda x, y: jnp.real(jnp.vdot(x, y)), left, right)
    )
    if not products:
        raise ValueError("A numerical vector must contain array leaves.")
    total = products[0]
    for product in products[1:]:
        total = total + product
    return total


def tree_norm(vector: PyTree[Any], /) -> Array:
    """Return the Euclidean norm of an array PyTree."""
    return jnp.sqrt(jnp.maximum(tree_inner(vector, vector), 0.0))


def tree_allfinite(vector: PyTree[Any], /) -> Array:
    """Return whether every array element in a nonempty PyTree is finite.

    JAX ``float0`` leaves represent trivial tangent spaces and have no nonfinite
    elements; they are retained rather than converted to ordinary numeric zeros.
    """
    values = tuple(
        jnp.asarray(True, dtype=jnp.bool_)
        if eqx.is_array(leaf) and leaf.dtype == jax.dtypes.float0
        else jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree.leaves(vector)
    )
    if not values:
        return jnp.asarray(False)
    finite = values[0]
    for value in values[1:]:
        finite = finite & value
    return finite


def tree_all(tree: PyTree[Any], /) -> Array:
    """Return the conjunction of all Boolean-like elements in a PyTree."""
    values = tuple(
        jnp.all(jnp.asarray(leaf, dtype=jnp.bool_)) for leaf in jax.tree.leaves(tree)
    )
    if not values:
        return jnp.asarray(False)
    result = values[0]
    for value in values[1:]:
        result = result & value
    return result


def tree_negative(vector: PyTree[Any], /) -> PyTree[Array]:
    """Negate every array leaf."""
    return jax.tree.map(lambda leaf: -leaf, vector)


def tree_scale(scale: Any, vector: PyTree[Any], /) -> PyTree[Array]:
    """Scale every array leaf."""
    return jax.tree.map(lambda leaf: scale * leaf, vector)


def tree_add(left: PyTree[Any], right: PyTree[Any], /) -> PyTree[Array]:
    """Add congruent PyTrees leafwise."""
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise ValueError("PyTree structures must match.")
    return jax.tree.map(jnp.add, left, right)


def tree_subtract(left: PyTree[Any], right: PyTree[Any], /) -> PyTree[Array]:
    """Subtract congruent PyTrees leafwise."""
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise ValueError("PyTree structures must match.")
    return jax.tree.map(jnp.subtract, left, right)


def tree_zeros_like(tree: PyTree[Any], /) -> PyTree[Array]:
    """Return one zero-valued PyTree with identical structure."""
    return jax.tree.map(jnp.zeros_like, tree)


def tree_add_scaled(
    parameters: PyTree[Any],
    direction: PyTree[Any],
    scale: Any,
    /,
) -> PyTree[Array]:
    """Return ``parameters + scale * direction`` leafwise."""
    return jax.tree.map(
        lambda parameter, tangent: parameter + scale * tangent,
        parameters,
        direction,
    )


def tree_where(
    condition: Any,
    proposed: PyTree[Any],
    current: PyTree[Any],
    /,
) -> PyTree[Array]:
    """Select between congruent PyTrees using one broadcastable condition."""
    return jax.tree.map(
        lambda new, old: jnp.where(condition, new, old),
        proposed,
        current,
    )


def uncancelled_direction(value: PyTree[Array], /) -> PyTree[Array]:
    """``s * v`` with fixed Rademacher signs ``s``: the direction of uncancelled terms.

    For a linear action ``A``, ``E_s ||A (s * v)||^2 = ||A diag(v)||_F^2``: the
    root-mean-square magnitude of the individual terms ``A_ij v_j`` whose sum
    ``A v`` may cancel (an exact kernel state, a balanced flux). Certificates
    scale their residuals by ``||A (s * v)||`` so that a state whose terms
    cancel to roundoff is measured against the magnitude of those terms, never
    against the cancelled sum itself. The signs are a fixed function of the
    leaf order and shapes, so the scale is deterministic.
    """
    leaves, treedef = jax.tree.flatten(value)
    key = jax.random.key(0)
    signed = [
        leaf
        * jax.random.rademacher(
            jax.random.fold_in(key, index), jnp.shape(leaf), dtype=jnp.int8
        ).astype(jnp.result_type(leaf))
        for index, leaf in enumerate(leaves)
    ]
    return jax.tree.unflatten(treedef, signed)


__all__ = [
    "validate_inexact_tree",
    "tree_add",
    "validate_real_inexact_tree",
    "tree_add_scaled",
    "tree_subtract",
    "tree_all",
    "tree_allfinite",
    "tree_inner",
    "tree_negative",
    "tree_norm",
    "tree_scale",
    "tree_where",
    "tree_zeros_like",
    "uncancelled_direction",
]
