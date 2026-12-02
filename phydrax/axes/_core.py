#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any, overload, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..typing import checked


@dataclass(frozen=True, slots=True)
class AxisKey:
    """Namespaced, stable semantic axis identity."""

    scope: str
    name: str

    def __post_init__(self) -> None:
        if not self.scope or not self.name:
            raise ValueError("AxisKey scope and name must be non-empty.")

    @property
    def identifier(self) -> str:
        return f"{self.scope}:{self.name}"


@dataclass(frozen=True, slots=True)
class Axis:
    """Finite semantic axis schema."""

    key: AxisKey
    size: int
    labels: tuple[str, ...] = ()
    support_id: str | None = None

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError("Axis size must be non-negative.")
        if self.labels and len(self.labels) != self.size:
            raise ValueError("Axis labels must match axis size.")

    def ref(self, *, slot: str = "value", variance: str = "neutral") -> AxisRef:
        return AxisRef(self, slot=slot, variance=variance)


@dataclass(frozen=True, slots=True)
class AxisRef:
    """One role-specific use of a semantic axis in an array layout."""

    axis: Axis
    slot: str = "value"
    variance: str = "neutral"

    def __post_init__(self) -> None:
        if not self.slot or not self.variance:
            raise ValueError("AxisRef slot and variance must be non-empty.")


@dataclass(frozen=True, slots=True)
class UnboundAxis:
    """One positional axis whose scientific identity has not been bound."""

    size: int

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError("Unbound axis size must be non-negative.")


AxisEntry = AxisRef | UnboundAxis


@dataclass(frozen=True, slots=True)
class AxisLayout:
    """Ordered finite axis layout for one dense JAX array."""

    axes: tuple[AxisEntry, ...]

    def __post_init__(self) -> None:
        references = [axis for axis in self.axes if isinstance(axis, AxisRef)]
        identities = [(axis.axis.key, axis.slot, axis.variance) for axis in references]
        if len(set(identities)) != len(identities):
            raise ValueError("AxisLayout cannot repeat an identical AxisRef.")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(
            axis.axis.size if isinstance(axis, AxisRef) else axis.size
            for axis in self.axes
        )

    @property
    def named_axes(self) -> tuple[AxisRef, ...]:
        return tuple(axis for axis in self.axes if isinstance(axis, AxisRef))

    @property
    def positional_axes(self) -> tuple[UnboundAxis, ...]:
        return tuple(axis for axis in self.axes if isinstance(axis, UnboundAxis))

    @classmethod
    def from_dims(
        cls,
        dims: tuple[str | None | AxisRef, ...],
        shape: tuple[int, ...],
        /,
    ) -> AxisLayout:
        if len(dims) != len(shape):
            raise ValueError("Axis dimensions must match array rank.")
        axes: list[AxisEntry] = []
        for dim, size in zip(dims, shape, strict=True):
            if isinstance(dim, AxisRef):
                if dim.axis.size != size:
                    raise ValueError("AxisRef size does not match array shape.")
                axes.append(dim)
            elif dim is None:
                axes.append(UnboundAxis(int(size)))
            else:
                name = str(dim)
                scope = (
                    "sampling"
                    if name.startswith("__phydra_blk__")
                    else "coordinate-grid"
                    if name.startswith("__phydra_sep__")
                    else "named-array"
                )
                axes.append(Axis(AxisKey(scope, name), int(size)).ref())
        return cls(tuple(axes))


@jax.tree_util.register_pytree_node_class
class AxisArray:
    """JAX array carrying a static semantic axis layout.

    Its representation describes array structure and axis identity, not numerical
    values or the Python object's address.
    """

    __array_priority__ = 1000

    def __init__(
        self,
        data: ArrayLike,
        /,
        *,
        axes: AxisLayout | tuple[str | None | AxisRef, ...] | None = None,
        dims: tuple[str | None | AxisRef, ...] | None = None,
    ) -> None:
        value = jnp.asarray(data)
        if axes is not None and dims is not None:
            raise ValueError("Provide axes or dims, not both.")
        specification = dims if axes is None else axes
        if specification is None:
            layout = AxisLayout(tuple(UnboundAxis(size) for size in value.shape))
        elif isinstance(specification, AxisLayout):
            layout = specification
        else:
            layout = AxisLayout.from_dims(tuple(specification), value.shape)
        if layout.shape != value.shape:
            raise ValueError(
                f"Axis layout shape {layout.shape} does not match data shape {value.shape}."
            )
        self.data = value
        self.layout = layout

    def __repr__(self) -> str:
        return f"AxisArray(data={eqx.tree_pformat(self.data)}, axes={self.layout!r})"

    def tree_flatten(self) -> tuple[tuple[Array], AxisLayout]:
        return (self.data,), self.layout

    @classmethod
    def tree_unflatten(cls, layout: AxisLayout, children: tuple[Any]) -> Self:
        (data,) = children
        if not eqx.is_array(data):
            obj = object.__new__(cls)
            obj.data = data
            obj.layout = layout
            return obj
        value = data
        axes = list(layout.axes)
        if value.ndim > len(axes):
            axes = [
                UnboundAxis(size) for size in value.shape[: value.ndim - len(axes)]
            ] + axes
        elif value.ndim < len(axes):
            removed = axes[: len(axes) - value.ndim]
            if any(not isinstance(axis, UnboundAxis) for axis in removed):
                raise ValueError("A JAX transform removed a bound semantic axis.")
            axes = axes[len(removed) :]
        adjusted = AxisLayout(
            tuple(
                UnboundAxis(int(size)) if isinstance(axis, UnboundAxis) else axis
                for axis, size in zip(axes, value.shape, strict=True)
            )
        )
        obj = object.__new__(cls)
        obj.data = value
        obj.layout = adjusted
        return obj

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def dims(self) -> tuple[str | None, ...]:
        return tuple(
            axis.axis.key.name if isinstance(axis, AxisRef) else None
            for axis in self.layout.axes
        )

    @property
    def named_dims(self) -> tuple[str, ...]:
        return tuple(dim for dim in self.dims if dim is not None)

    @property
    def named_shape(self) -> dict[str, int]:
        return {
            axis.axis.key.name: axis.axis.size
            for axis in self.layout.axes
            if isinstance(axis, AxisRef)
        }

    @property
    def positional_shape(self) -> tuple[int, ...]:
        return tuple(
            axis.size for axis in self.layout.axes if isinstance(axis, UnboundAxis)
        )

    def unwrap(self, expected: AxisLayout | None = None, /) -> Array:
        if expected is not None and self.layout != expected:
            raise ValueError("AxisArray layout does not match the expected layout.")
        return self.data

    def with_data(self, data: ArrayLike, /) -> AxisArray:
        return AxisArray(data, axes=self.layout)

    def _aligned_refs(
        self,
        references: tuple[AxisRef, ...],
        sizes: dict[AxisRef, int],
        /,
    ) -> Array:
        positions = {
            axis: index
            for index, axis in enumerate(self.layout.axes)
            if isinstance(axis, AxisRef)
        }
        positional_positions = [
            index
            for index, axis in enumerate(self.layout.axes)
            if isinstance(axis, UnboundAxis)
        ]
        present = [axis for axis in references if axis in positions]
        permutation = [positions[axis] for axis in present] + positional_positions
        value = (
            self.data
            if permutation == list(range(self.ndim))
            else jnp.transpose(self.data, permutation)
        )
        present_sizes = [axis.axis.size for axis in present]
        positional = [self.shape[index] for index in positional_positions]
        reshape: list[int] = []
        cursor = 0
        for axis in references:
            if axis in positions:
                reshape.append(present_sizes[cursor])
                cursor += 1
            else:
                reshape.append(1)
        reshape.extend(positional)
        value = jnp.reshape(value, tuple(reshape))
        target = tuple(sizes[axis] for axis in references) + tuple(positional)
        return jnp.broadcast_to(value, target)

    @staticmethod
    def _coerce(value: Any) -> AxisArray:
        return value if isinstance(value, AxisArray) else AxisArray(value)

    def _binary(
        self, other: Any, operation: Callable[[Array, Array], Array], /
    ) -> AxisArray:
        right = self._coerce(other)
        references = tuple(
            dict.fromkeys((*self.layout.named_axes, *right.layout.named_axes))
        )
        sizes: dict[AxisRef, int] = {}
        left_set = set(self.layout.named_axes)
        right_set = set(right.layout.named_axes)
        left_only = left_set - right_set
        right_only = right_set - left_set
        automatic_outer_scopes = {"sampling", "coordinate-grid"}
        if (
            left_only
            and right_only
            and any(
                reference.axis.key.scope not in automatic_outer_scopes
                for reference in (*left_only, *right_only)
            )
        ):
            raise ValueError(
                "Disjoint semantic axes require an explicit outer-product plan."
            )
        for field in (self, right):
            for reference in field.layout.named_axes:
                previous = sizes.get(reference)
                size = reference.axis.size
                if previous is not None and previous != size:
                    raise ValueError(
                        f"Axis {reference.axis.key.identifier!r} has incompatible sizes."
                    )
                sizes[reference] = size
        left_data = self._aligned_refs(references, sizes)
        right_data = right._aligned_refs(references, sizes)
        positional_rank = max(
            len(self.positional_shape),
            len(right.positional_shape),
        )
        left_data = jnp.reshape(
            left_data,
            left_data.shape + (1,) * (positional_rank - len(self.positional_shape)),
        )
        right_data = jnp.reshape(
            right_data,
            right_data.shape + (1,) * (positional_rank - len(right.positional_shape)),
        )
        result = operation(left_data, right_data)
        layout = AxisLayout(
            references
            + tuple(UnboundAxis(size) for size in result.shape[len(references) :])
        )
        return AxisArray(result, axes=layout)

    @checked
    def broadcast_like(self, other: AxisArray, /) -> AxisArray:
        references = tuple(
            dict.fromkeys((*self.layout.named_axes, *other.layout.named_axes))
        )
        sizes: dict[AxisRef, int] = {}
        for field in (self, other):
            for reference in field.layout.named_axes:
                previous = sizes.get(reference)
                if previous is not None and previous != reference.axis.size:
                    raise ValueError(
                        f"Axis {reference.axis.key.identifier!r} has incompatible sizes."
                    )
                sizes[reference] = reference.axis.size
        value = self._aligned_refs(references, sizes)
        positional_shape = jnp.broadcast_shapes(
            value.shape[len(references) :],
            other.positional_shape,
        )
        value = jnp.broadcast_to(
            value,
            tuple(sizes[reference] for reference in references) + positional_shape,
        )
        return AxisArray(
            value,
            axes=AxisLayout(
                references + tuple(UnboundAxis(size) for size in positional_shape)
            ),
        )

    def order_as(self, *dims: str | AxisRef) -> AxisArray:
        by_name: dict[str, list[AxisRef]] = {}
        for reference in self.layout.named_axes:
            by_name.setdefault(reference.axis.key.name, []).append(reference)
        resolved: list[AxisRef] = []
        for dim in dims:
            if isinstance(dim, AxisRef):
                reference = dim
            else:
                candidates = by_name.get(str(dim), [])
                if len(candidates) != 1:
                    raise ValueError(
                        f"Axis name {dim!r} is absent or ambiguous; pass an AxisRef."
                    )
                reference = candidates[0]
            resolved.append(reference)
        references = tuple(resolved)
        if len(set(references)) != len(references) or set(references) != set(
            self.layout.named_axes
        ):
            raise ValueError("order_as must identify every bound axis exactly once.")
        sizes = {reference: reference.axis.size for reference in references}
        value = self._aligned_refs(references, sizes)
        return AxisArray(
            value,
            axes=AxisLayout(
                references + tuple(UnboundAxis(size) for size in self.positional_shape)
            ),
        )

    def __add__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.add)

    def __radd__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._coerce(other)._binary(self, jnp.add)

    def __sub__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.subtract)

    def __rsub__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._coerce(other)._binary(self, jnp.subtract)

    def __mul__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.multiply)

    def __rmul__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._coerce(other)._binary(self, jnp.multiply)

    def __truediv__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.divide)

    def __rtruediv__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._coerce(other)._binary(self, jnp.divide)

    def __pow__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.power)

    def __neg__(self) -> AxisArray:
        return AxisArray(-self.data, axes=self.layout)

    def __abs__(self) -> AxisArray:
        return AxisArray(jnp.abs(self.data), axes=self.layout)

    def __matmul__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.matmul)

    # Elementwise array comparison intentionally returns an AxisArray, as jax.Array does.
    def __eq__(self, other: object) -> AxisArray:  # ty: ignore[incompatible-method-override]
        return self._binary(other, jnp.equal)

    # Elementwise array comparison intentionally returns an AxisArray, as jax.Array does.
    def __ne__(self, other: object) -> AxisArray:  # ty: ignore[incompatible-method-override]
        return self._binary(other, jnp.not_equal)

    def __lt__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.less)

    def __le__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.less_equal)

    def __gt__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.greater)

    def __ge__(self, other: AxisArray | ArrayLike) -> AxisArray:
        return self._binary(other, jnp.greater_equal)


def axis_array(
    data: ArrayLike,
    /,
    *,
    dims: tuple[str | None | AxisRef, ...] | None = None,
) -> AxisArray:
    return AxisArray(data, dims=dims)


@dataclass(frozen=True, slots=True)
class AxisAlignmentPlan:
    """Prepared named-axis alignment into one target layout."""

    source: AxisLayout
    target: AxisLayout

    def apply(self, value: AxisArray, /) -> AxisArray:
        if value.layout != self.source:
            raise ValueError("Axis alignment input layout does not match its plan.")
        references = tuple(axis for axis in self.target.axes if isinstance(axis, AxisRef))
        sizes = {reference: reference.axis.size for reference in references}
        aligned = value._aligned_refs(references, sizes)
        if aligned.shape != self.target.shape:
            aligned = jnp.broadcast_to(aligned, self.target.shape)
        return AxisArray(aligned, axes=self.target)


@dataclass(frozen=True, slots=True)
class AxisReductionPlan:
    """Prepared reduction of selected semantic axes."""

    source: AxisLayout
    reduced: tuple[AxisKey, ...]

    @property
    def target(self) -> AxisLayout:
        keys = set(self.reduced)
        return AxisLayout(
            tuple(
                axis
                for axis in self.source.axes
                if not isinstance(axis, AxisRef) or axis.axis.key not in keys
            )
        )

    def apply(self, value: AxisArray, /) -> AxisArray:
        if value.layout != self.source:
            raise ValueError("Axis reduction input layout does not match its plan.")
        positions = tuple(
            index
            for index, axis in enumerate(self.source.axes)
            if isinstance(axis, AxisRef) and axis.axis.key in set(self.reduced)
        )
        result = jnp.sum(value.data, axis=positions)
        return AxisArray(result, axes=self.target)


@dataclass(frozen=True, slots=True)
class PairwiseAxisContractionPlan:
    """Prepared pairwise contraction between two axis layouts."""

    left: AxisLayout
    right: AxisLayout
    pairs: tuple[tuple[AxisRef, AxisRef], ...]

    @property
    def target(self) -> AxisLayout:
        left_reduced = {left for left, _ in self.pairs}
        right_reduced = {right for _, right in self.pairs}
        return AxisLayout(
            tuple(axis for axis in self.left.axes if axis not in left_reduced)
            + tuple(axis for axis in self.right.axes if axis not in right_reduced)
        )

    def apply(self, left: AxisArray, right: AxisArray, /) -> AxisArray:
        if left.layout != self.left or right.layout != self.right:
            raise ValueError("Axis contraction inputs do not match their plan.")
        left_positions = tuple(self.left.axes.index(axis) for axis, _ in self.pairs)
        right_positions = tuple(self.right.axes.index(axis) for _, axis in self.pairs)
        for left_axis, right_axis in self.pairs:
            if left_axis.axis.size != right_axis.axis.size:
                raise ValueError("Contracted axes must have equal sizes.")
        result = jnp.tensordot(
            left.data,
            right.data,
            axes=(left_positions, right_positions),
        )
        return AxisArray(result, axes=self.target)


def align_to(value: AxisArray, layout: AxisLayout, /) -> AxisArray:
    return AxisAlignmentPlan(value.layout, layout).apply(value)


def reduce_axes(
    value: AxisArray,
    axes: Sequence[AxisKey],
    /,
) -> AxisArray:
    return AxisReductionPlan(value.layout, tuple(axes)).apply(value)


@overload
def cmap(
    function: Callable[..., Any], /, *, out_axes: str = "leading"
) -> Callable[..., Any]: ...


@overload
def cmap(
    function: None = None, /, *, out_axes: str = "leading"
) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...


def cmap(
    function: Callable[..., Any] | None = None, /, *, out_axes: str = "leading"
) -> Callable[..., Any] | Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Map one positional kernel over the union of bound array axes.

    Every array output is an `AxisArray` whose leading axes are the mapped bound
    axes; with no `AxisArray` inputs nothing is mapped and all output axes are
    unbound.
    """
    if out_axes != "leading":
        raise ValueError("Native cmap supports out_axes='leading'.")

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            leaves = jax.tree.leaves(
                (args, kwargs),
                is_leaf=lambda value: isinstance(value, AxisArray),
            )
            fields = [leaf for leaf in leaves if isinstance(leaf, AxisArray)]
            references = tuple(
                dict.fromkeys(
                    reference for field in fields for reference in field.layout.named_axes
                )
            )
            sizes: dict[AxisRef, int] = {}
            for field in fields:
                for reference in field.layout.named_axes:
                    previous = sizes.get(reference)
                    if previous is not None and previous != reference.axis.size:
                        raise ValueError(
                            f"Axis {reference.axis.key.identifier!r} has incompatible sizes."
                        )
                    sizes[reference] = reference.axis.size

            def unwrap(value: object) -> object:
                if not isinstance(value, AxisArray):
                    return value
                return value._aligned_refs(references, sizes)

            packed = jax.tree.map(
                unwrap,
                (args, kwargs),
                is_leaf=lambda value: isinstance(value, AxisArray),
            )
            packed_axes = jax.tree.map(
                lambda value: 0 if isinstance(value, AxisArray) else None,
                (args, kwargs),
                is_leaf=lambda value: isinstance(value, AxisArray),
            )

            def call_packed(arguments: tuple[tuple[Any, ...], dict[str, Any]]) -> Any:
                positional, keyword = arguments
                return fn(*positional, **keyword)

            mapped = call_packed
            for _ in references:
                mapped = jax.vmap(mapped, in_axes=(packed_axes,))
            result = mapped(packed)

            def rewrap(value: object) -> object:

                if not isinstance(value, (jax.Array, jnp.ndarray)):
                    return value
                return AxisArray(
                    value,
                    axes=AxisLayout(
                        references
                        + tuple(
                            UnboundAxis(size) for size in value.shape[len(references) :]
                        )
                    ),
                )

            return jax.tree.map(rewrap, result)

        return wrapped

    return decorate(function) if function is not None else decorate


def outer(left: AxisArray, right: AxisArray, /) -> AxisArray:
    """Form one explicit Cartesian product across disjoint semantic axes."""
    if not isinstance(left, AxisArray) or not isinstance(right, AxisArray):
        raise TypeError("outer requires two AxisArray values.")
    references = tuple(dict.fromkeys((*left.layout.named_axes, *right.layout.named_axes)))
    sizes = {reference: reference.axis.size for reference in references}
    left_data = left._aligned_refs(references, sizes)
    right_data = right._aligned_refs(references, sizes)
    positional_rank = max(
        len(left.positional_shape),
        len(right.positional_shape),
    )
    left_data = left_data.reshape(
        left_data.shape + (1,) * (positional_rank - len(left.positional_shape))
    )
    right_data = right_data.reshape(
        right_data.shape + (1,) * (positional_rank - len(right.positional_shape))
    )
    result = left_data * right_data
    return AxisArray(
        result,
        axes=AxisLayout(
            references
            + tuple(UnboundAxis(size) for size in result.shape[len(references) :])
        ),
    )


__all__ = [
    "Axis",
    "AxisAlignmentPlan",
    "AxisArray",
    "outer",
    "PairwiseAxisContractionPlan",
    "AxisKey",
    "AxisLayout",
    "AxisReductionPlan",
    "AxisRef",
    "UnboundAxis",
    "align_to",
    "axis_array",
    "cmap",
    "reduce_axes",
]
