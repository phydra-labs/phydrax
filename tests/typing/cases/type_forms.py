"""Key, PyTree, and closed selector aliases must be valid type forms."""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

from jax import Array

from phydrax.typing import PRNGKey, PyTree


Mode: TypeAlias = Literal["dense", "sparse"]
UndeclaredMode: type = Literal["dense", "sparse"]  # ty: ignore[invalid-assignment]


def draw(key: PRNGKey, /) -> Array:
    return key


def accept_tree(
    tree: PyTree, typed: PyTree[Array], nested: PyTree[dict[str, Any]], /
) -> None: ...


def select(mode: Mode, /) -> None: ...


def undeclared(mode: UndeclaredMode, /) -> None: ...  # ty: ignore[invalid-type-form]


select("dense")
select("matrix-free")  # ty: ignore[invalid-argument-type]
