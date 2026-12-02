#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Canonical scalar dtype names and dtype rules.

This leaf owns the supported precision dtype table and dtype classification. It
imports no other Phydrax module so that strict-module construction and the typing
plan can depend on it without cycles. It never allocates arrays or inspects array
values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import get_args, Literal, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike


RealPrecisionDType: TypeAlias = Literal[
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float16",
    "bfloat16",
    "float32",
    "float64",
]
ComplexPrecisionDType: TypeAlias = Literal["complex64", "complex128"]
ScalarPrecisionDType: TypeAlias = RealPrecisionDType | ComplexPrecisionDType
DTypeCategory: TypeAlias = Literal[
    "boolean", "integer", "floating", "complex", "inexact", "numeric", "prng_key"
]

# The Literal aliases are the single declaration of the supported names; the
# typed tuples let membership checks narrow a canonical name to its alias.
_REAL_PRECISION_DTYPES: tuple[RealPrecisionDType, ...] = get_args(RealPrecisionDType)
_PRECISION_DTYPES: tuple[ScalarPrecisionDType, ...] = (
    *_REAL_PRECISION_DTYPES,
    *get_args(ComplexPrecisionDType),
)


def canonical_dtype(value: DTypeLike, /) -> np.dtype:
    """Return the JAX-canonical dtype object named by `value`."""
    return jax.dtypes.canonicalize_dtype(jnp.dtype(value))


def is_precision_dtype(value: DTypeLike, /) -> bool:
    """Return whether ``value`` resolves to a supported precision dtype."""
    return canonical_dtype(value).name in _PRECISION_DTYPES


def precision_dtype_name(value: DTypeLike, /) -> ScalarPrecisionDType:
    """Return one canonical supported JAX scalar dtype name."""
    name = canonical_dtype(value).name
    if name not in _PRECISION_DTYPES:
        raise ValueError(f"Unsupported precision dtype {name!r}.")
    return name


def real_precision_dtype_name(value: DTypeLike, /) -> RealPrecisionDType:
    """Return one canonical supported real floating dtype name."""
    name = precision_dtype_name(value)
    if name not in _REAL_PRECISION_DTYPES:
        raise ValueError(f"Precision dtype {name!r} is not real floating-point.")
    return name


def complex_precision_dtype(value: DTypeLike, /) -> ComplexPrecisionDType:
    """Return the complex companion used for one real precision dtype."""
    name = real_precision_dtype_name(value)
    return "complex128" if name == "float64" else "complex64"


# Exact value-set inclusion edges (F_child ⊂ F_parent) in the supported floating
# lattice. float16 and bfloat16 are incomparable (neither embeds in the other),
# and real formats do not embed in complex formats for structural lowering.
_DIRECT_EMBEDDINGS: dict[ScalarPrecisionDType, tuple[ScalarPrecisionDType, ...]] = {
    "float8_e4m3fn": ("float16", "bfloat16"),
    "float8_e5m2": ("float8_e5m2fnuz",),
    "float8_e4m3fnuz": ("float16", "bfloat16"),
    "float8_e5m2fnuz": ("float16", "bfloat16"),
    "float16": ("float32",),
    "bfloat16": ("float32",),
    "float32": ("float64",),
    "float64": (),
    "complex64": ("complex128",),
    "complex128": (),
}


def _compute_embedded_sets() -> dict[
    ScalarPrecisionDType, frozenset[ScalarPrecisionDType]
]:
    reachable: dict[ScalarPrecisionDType, frozenset[ScalarPrecisionDType]] = {}

    def ancestors(name: ScalarPrecisionDType) -> frozenset[ScalarPrecisionDType]:
        cached = reachable.get(name)
        if cached is not None:
            return cached
        parents = _DIRECT_EMBEDDINGS[name]
        closure: set[ScalarPrecisionDType] = {name}
        for parent in parents:
            closure.update(ancestors(parent))
        result = frozenset(closure)
        reachable[name] = result
        return result

    for dtype_name in _PRECISION_DTYPES:
        ancestors(dtype_name)
    return reachable


_EMBEDDED_PARENTS: dict[ScalarPrecisionDType, frozenset[ScalarPrecisionDType]] = (
    _compute_embedded_sets()
)
_SUB_FLOAT32_REAL_DTYPES: frozenset[ScalarPrecisionDType] = frozenset(
    name
    for name in _REAL_PRECISION_DTYPES
    if name != "float32" and "float32" in _EMBEDDED_PARENTS[name]
)


def format_embeds(child: DTypeLike, parent: DTypeLike, /) -> bool:
    """Return whether every finite value of ``child`` is exactly representable in ``parent``.

    This encodes the exact format-inclusion partial order (``F_child ⊆ F_parent``)
    within the real or complex scalar family: ``float16`` and ``bfloat16`` are
    incomparable, and real formats do not embed in complex formats.
    Inclusion concerns numerical finite values, not signed-zero or NaN encodings.
    """
    child_name = precision_dtype_name(child)
    parent_name = precision_dtype_name(parent)
    return parent_name in _EMBEDDED_PARENTS[child_name]


def strictly_narrower(child: DTypeLike, parent: DTypeLike, /) -> bool:
    """Return whether ``child`` strictly embeds in ``parent`` (``F_child ⊂ F_parent``)."""
    child_name = precision_dtype_name(child)
    parent_name = precision_dtype_name(parent)
    return child_name != parent_name and parent_name in _EMBEDDED_PARENTS[child_name]


def _real_component(name: ScalarPrecisionDType, /) -> RealPrecisionDType:
    match name:
        case "complex64":
            return "float32"
        case "complex128":
            return "float64"
        case _:
            return name


def _join_real_precision_dtypes(
    names: tuple[RealPrecisionDType, ...],
    /,
) -> RealPrecisionDType:
    common: frozenset[ScalarPrecisionDType] = frozenset.intersection(
        *(_EMBEDDED_PARENTS[name] for name in names)
    )
    for _ in _REAL_PRECISION_DTYPES:
        for candidate in _REAL_PRECISION_DTYPES:
            if candidate in common and common.issubset(_EMBEDDED_PARENTS[candidate]):
                return candidate
        minimal = tuple(
            candidate
            for candidate in _REAL_PRECISION_DTYPES
            if candidate in common
            and not any(
                other != candidate and candidate in _EMBEDDED_PARENTS[other]
                for other in common
            )
        )
        common = frozenset.intersection(*(_EMBEDDED_PARENTS[name] for name in minimal))
    return "float64"


def join_precision_dtype(*values: DTypeLike) -> ScalarPrecisionDType:
    """Return the exact lattice join of one or more precision dtypes."""
    if not values:
        raise ValueError("join_precision_dtype requires at least one precision dtype.")
    names = tuple(precision_dtype_name(value) for value in values)
    first = names[0]
    if all(name == first for name in names[1:]):
        return first
    any_complex = any(name not in _REAL_PRECISION_DTYPES for name in names)
    real_names = tuple(_real_component(name) for name in names)
    real_join = _join_real_precision_dtypes(real_names)
    if any_complex:
        return complex_precision_dtype(real_join)
    return real_join


def accumulation_dtype_for(storage: DTypeLike, /) -> ScalarPrecisionDType:
    """Return the minimum safe accumulation dtype (at least ``float32``) for ``storage``."""
    name = precision_dtype_name(storage)
    if name in _SUB_FLOAT32_REAL_DTYPES:
        return "float32"
    return name


def inexact_result_type(*values: object) -> np.dtype:
    """Return the JAX result dtype of ``values``, promoted to an inexact dtype.

    Floating and complex inputs keep their precision (``float32`` stays
    ``float32``); integer, boolean, and empty inputs use JAX's canonical default
    floating dtype. Equivalent to ``jnp.result_type(*values, float)``, where the
    weakly typed Python ``float`` never widens an inexact input.
    """
    if values:
        dtype = jnp.result_type(*values)
        if jnp.issubdtype(dtype, jnp.inexact):
            return dtype
    return jax.dtypes.canonicalize_dtype(jnp.float64)


@dataclass(frozen=True, slots=True)
class DTypeRule:
    """One accepted dtype: an exact declared dtype or a dtype category."""

    exact: np.dtype | None
    category: DTypeCategory | None

    def __post_init__(self) -> None:
        if (self.exact is None) == (self.category is None):
            raise ValueError("A dtype rule names exactly one exact dtype or category.")

    @property
    def label(self) -> str:
        return self.exact.name if self.exact is not None else str(self.category)


def exact_dtype_rule(value: DTypeLike, /) -> DTypeRule:
    """Return the rule accepting only the declared NumPy dtype named by `value`."""
    return DTypeRule(np.dtype(value), None)


def category_dtype_rule(category: DTypeCategory, /) -> DTypeRule:
    """Return the rule accepting every dtype of one category."""
    return DTypeRule(None, category)


def dtype_matches(rule: DTypeRule, dtype: np.dtype, /) -> bool:
    """Return whether `dtype` satisfies `rule`, without inspecting array values."""
    if rule.exact is not None:
        return dtype == rule.exact
    match rule.category:
        case "boolean":
            return dtype == np.dtype(np.bool_)
        case "integer":
            return bool(jnp.issubdtype(dtype, jnp.integer))
        case "floating":
            return bool(jnp.issubdtype(dtype, jnp.floating))
        case "complex":
            return bool(jnp.issubdtype(dtype, jnp.complexfloating))
        case "inexact":
            return bool(jnp.issubdtype(dtype, jnp.inexact))
        case "numeric":
            return bool(jnp.issubdtype(dtype, jnp.number))
        case "prng_key":
            return bool(jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key))
        case None:
            raise ValueError("A dtype rule names exactly one exact dtype or category.")


__all__ = [
    "ComplexPrecisionDType",
    "RealPrecisionDType",
    "ScalarPrecisionDType",
    "accumulation_dtype_for",
    "complex_precision_dtype",
    "format_embeds",
    "is_precision_dtype",
    "join_precision_dtype",
    "precision_dtype_name",
    "real_precision_dtype_name",
    "strictly_narrower",
]
