#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from collections.abc import Sequence
from math import prod
from typing import Any, Literal, TypeAlias

from .._model import register_artifact_value
from .._model._array import model_value_shape, ModelInputSize


SizeLike: TypeAlias = int | Sequence[int] | Literal["scalar"]


def _identity(*args: Any, **kwargs: Any) -> Any:
    del kwargs
    if not args:
        return None
    if len(args) == 1:
        return args[0]
    return args


register_artifact_value("phydrax.nn.utility:identity", _identity)


def _tuple(item: Any, /) -> tuple[Any, ...] | None:
    if item is None:
        return None
    if isinstance(item, str):
        return (item,)
    if isinstance(item, Sequence):
        return tuple(item)
    return (item,)


def _get_value_shape(size: SizeLike | ModelInputSize) -> tuple[int, ...]:
    """Convert a value-size specification to a trailing value shape.

    Rules:
    - `"scalar"` -> `()`
    - `k` -> `(k,)`
    - `(s1, s2, ...)` -> `(s1, s2, ...)`

    `()` is treated as scalar.
    """
    shape = model_value_shape(size)
    if any(s <= 0 for s in shape):
        raise ValueError(f"Shape entries must be positive; got {shape!r}.")
    return shape


def _canonical_size(
    size: SizeLike | ModelInputSize,
) -> int | tuple[int, ...] | Literal["scalar"]:
    """Normalize a size-like spec to a stable representation.

    - scalar -> `"scalar"`
    - 1D -> `int`
    - rank>=2 -> `tuple[int, ...]`
    """
    shape = _get_value_shape(size)
    if not shape:
        return "scalar"
    if len(shape) == 1:
        return int(shape[0])
    return shape


def _get_size(size: SizeLike | ModelInputSize) -> int:
    """Convert a size/shape specification to an integer feature count.

    - `"scalar"` -> 1
    - `k` -> `k`
    - `(s1, ..., sr)` -> `∏ si`
    """
    return int(prod(_get_value_shape(size)))
