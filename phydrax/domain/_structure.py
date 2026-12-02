#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp

import phydrax.axes as cx
from phydrax.typing import PyTree

from .._frozendict import frozendict
from .._sampling import DesignLike, resolve_design, UnitDesign
from .._strict import StrictModule
from ..discretization._axis import AbstractAxisSpec, AxisDiscretization, TensorGridPlan


_AXIS_PREFIX = "__phydra_blk__"
_SEP_AXIS_PREFIX = "__phydra_sep__"
_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


Points: TypeAlias = frozendict[str, PyTree[cx.AxisArray]]
NumPoints: TypeAlias = int | tuple[int, ...]


def _validate_label(label: str) -> None:
    if not _LABEL_RE.fullmatch(label):
        raise ValueError(
            f"Invalid domain label {label!r}. Labels must match {_LABEL_RE.pattern!r}."
        )


def _axis_name_for_block(block: tuple[str, ...]) -> str:
    return _AXIS_PREFIX + "__".join(block)


def _axis_name_for_coord(label: str, axis: int, /) -> str:
    _validate_label(label)
    return f"{_SEP_AXIS_PREFIX}{label}__{int(axis)}"


def _validate_reserved_axes(points: Points, *, allowed_axes: frozenset[str]) -> None:
    leaves = jax.tree_util.tree_leaves(
        points, is_leaf=lambda x: isinstance(x, cx.AxisArray)
    )
    for leaf in leaves:
        if not isinstance(leaf, cx.AxisArray):
            continue
        for dim in leaf.named_dims:
            if dim is None:
                continue
            if dim.startswith(_AXIS_PREFIX):
                if dim not in allowed_axes:
                    raise ValueError(
                        "Found reserved sampling-axis dim not declared in SampleLayout: "
                        f"{dim!r}. Allowed: {tuple(sorted(allowed_axes))!r}."
                    )


def _validate_reserved_sep_axes(points: Points, *, allowed_axes: frozenset[str]) -> None:
    leaves = jax.tree_util.tree_leaves(
        points, is_leaf=lambda x: isinstance(x, cx.AxisArray)
    )
    for leaf in leaves:
        if not isinstance(leaf, cx.AxisArray):
            continue
        for dim in leaf.named_dims:
            if dim is None:
                continue
            if dim.startswith(_SEP_AXIS_PREFIX):
                if dim not in allowed_axes:
                    raise ValueError(
                        "Found reserved grid axis not declared in GridBatch: "
                        f"{dim!r}. Allowed: {tuple(sorted(allowed_axes))!r}."
                    )


class SampleLayout(StrictModule):
    r"""Describes how a product domain is sampled into named axes.

    Phydrax uses *labeled* product domains, e.g. $\Omega = \Omega_x \times \Omega_t$
    with labels `"x"` and `"t"`. When sampling points from a `DomainComponent`,
    we often want to control which variables are sampled *jointly* and which are
    sampled in separate blocks.

    A `SampleLayout` defines a partition of the (non-fixed) labels into blocks
    `(B_1, \dots, B_k)`. For each block $B_j$ we sample $n_j$ joint points in
    $\prod_{\ell\in B_j}\Omega_\ell$. Each block corresponds to one named sampling
    axis (e.g. `__phydra_blk__x__t`), and values evaluated on the resulting
    `PointBatch` are `phydrax.axes.AxisArray`s carrying those axis names.

    For example:

    - `SampleLayout((("x", "t"),))` samples paired space-time points.
    - `SampleLayout((("x",), ("t",)))` samples space and time independently,
      producing a Cartesian product grid in evaluation.
    """

    blocks: tuple[tuple[str, ...], ...]
    axis_names: tuple[str, ...] | None = None

    def __init__(
        self,
        blocks: tuple[tuple[str, ...], ...],
        *,
        axis_names: tuple[str, ...] | None = None,
    ) -> None:
        for block in blocks:
            for label in block:
                _validate_label(label)
        if axis_names is not None:
            if len(axis_names) != len(blocks):
                raise ValueError("axis_names must have the same length as blocks.")
            for name in axis_names:
                if not name.startswith(_AXIS_PREFIX):
                    raise ValueError(
                        f"Invalid axis name {name!r}. Must start with {_AXIS_PREFIX!r}."
                    )
        self.blocks = blocks
        self.axis_names = axis_names

    def canonicalize(
        self,
        domain_labels: tuple[str, ...],
        *,
        fixed_labels: frozenset[str] = frozenset(),
    ) -> "SampleLayout":
        r"""Return a structure with blocks ordered canonically for a domain.

        Canonicalization enforces:

        - Every non-fixed domain label appears in exactly one block.
        - Each block is sorted in the order it appears in `domain_labels`.
        - `axis_names` is set (generated if missing).

        This is required before constructing a `PointBatch`, since named axes are
        derived from the canonical blocks.
        """
        for label in domain_labels:
            _validate_label(label)

        domain_pos = {lbl: i for i, lbl in enumerate(domain_labels)}
        seen: set[str] = set()
        canon_blocks: list[tuple[str, ...]] = []
        for block in self.blocks:
            block_set = set(block)
            if block_set & fixed_labels:
                fixed = sorted(block_set & fixed_labels)
                raise ValueError(
                    f"SampleLayout includes fixed labels {fixed}; fixed labels must not appear in blocks."
                )
            if len(block_set) != len(block):
                raise ValueError(f"Duplicate labels in block {block}.")
            if seen & block_set:
                dup = sorted(seen & block_set)
                raise ValueError(f"Label(s) {dup} appear in more than one block.")
            seen |= block_set
            try:
                canon = tuple(sorted(block_set, key=lambda s: domain_pos[s]))
            except KeyError as e:
                raise ValueError(
                    f"Unknown label {e.args[0]!r} in SampleLayout; expected subset of {domain_labels}."
                ) from None
            canon_blocks.append(canon)

        remaining = [
            lbl for lbl in domain_labels if (lbl not in seen and lbl not in fixed_labels)
        ]
        if remaining:
            raise ValueError(
                f"SampleLayout does not cover all non-fixed labels; missing {tuple(remaining)!r}."
            )

        if self.axis_names is None:
            axis_names = tuple(_axis_name_for_block(b) for b in canon_blocks)
        else:
            axis_names = self.axis_names
        return SampleLayout(tuple(canon_blocks), axis_names=axis_names)

    def axis_for(self, label: str) -> str | None:
        """Return the sampling axis name corresponding to `label` (or `None` if fixed)."""
        if self.axis_names is None:
            raise ValueError(
                "SampleLayout.axis_for requires axis_names to be set (call canonicalize first)."
            )
        for block, name in zip(self.blocks, self.axis_names, strict=True):
            if label in block:
                return name
        return None


AxisSampling: TypeAlias = (
    int
    | tuple[int, ...]
    | AbstractAxisSpec
    | tuple[AbstractAxisSpec, ...]
    | TensorGridPlan
)


class PointSampling(StrictModule):
    """Declarative point-sampling request for one component."""

    count: NumPoints = eqx.field(static=True)
    layout: SampleLayout | None
    design: UnitDesign

    def __init__(
        self,
        count: NumPoints,
        /,
        *,
        layout: SampleLayout | None = None,
        design: DesignLike = "latin_hypercube",
    ) -> None:
        if isinstance(count, bool):
            raise TypeError("PointSampling counts must be integers.")
        counts = (count,) if isinstance(count, int) else tuple(count)
        if any(isinstance(n, bool) or not isinstance(n, int) for n in counts):
            raise TypeError("PointSampling counts must be integers.")
        if any(n < 0 for n in counts):
            raise ValueError("PointSampling counts must be non-negative.")
        if layout is not None and not isinstance(layout, SampleLayout):
            raise TypeError("PointSampling.layout must be a SampleLayout or None.")
        self.count = counts[0] if isinstance(count, int) else counts
        self.layout = layout
        self.design = resolve_design(design)


class GridSampling(StrictModule):
    """Coordinate-grid request with optional dense sampling for other labels."""

    axes: frozendict[str, AxisSampling]
    dense: PointSampling | None
    design: UnitDesign

    def __init__(
        self,
        axes: Mapping[
            str,
            int
            | Sequence[int]
            | AbstractAxisSpec
            | Sequence[AbstractAxisSpec]
            | TensorGridPlan,
        ],
        /,
        *,
        dense: PointSampling | None = None,
        design: DesignLike = "latin_hypercube",
    ) -> None:
        normalized: dict[str, AxisSampling] = {}
        for label, request in axes.items():
            _validate_label(label)
            if isinstance(request, bool):
                raise TypeError("GridSampling counts must be integers.")
            if isinstance(request, int) and request <= 0:
                raise ValueError("GridSampling counts must be positive.")
            if isinstance(request, (int, AbstractAxisSpec, TensorGridPlan)):
                normalized[label] = request
            else:
                values = tuple(request)
                if any(isinstance(value, bool) for value in values):
                    raise TypeError("GridSampling counts must be integers.")
                if any(isinstance(value, int) and value <= 0 for value in values):
                    raise ValueError("GridSampling counts must be positive.")
                normalized[label] = values
        if not normalized:
            raise ValueError("GridSampling.axes must be non-empty.")
        if dense is not None and not isinstance(dense, PointSampling):
            raise TypeError("GridSampling.dense must be a PointSampling or None.")
        self.axes = frozendict(normalized)
        self.dense = dense
        self.design = resolve_design(design)


SamplingPlan: TypeAlias = PointSampling | GridSampling


class PointBatch(StrictModule, Mapping[str, PyTree[cx.AxisArray]]):  # ty: ignore[incompatible-method-override]
    r"""A labeled batch of sampled points with explicit axis semantics.

    A `PointBatch` is a mapping `{label: phydrax.axes.AxisArray}` paired with a canonicalized
    `SampleLayout`. Each label's point array is stored as a `phydrax.axes.AxisArray`
    whose named axes correspond to the sampling block(s) that include that label.

    If a label is in a block with axis name `a`, then its sampled points carry a named
    dimension `a` of length equal to the number of samples in that block.
    """

    points: Points
    structure: SampleLayout
    metadata: frozendict[str, Any]

    def __init__(
        self,
        points: Points,
        structure: SampleLayout,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct a `PointBatch` from sampled points and a canonical layout."""
        if structure.axis_names is None:
            raise ValueError(
                "PointBatch requires a canonicalized SampleLayout (axis_names set)."
            )
        _validate_reserved_axes(points, allowed_axes=frozenset(structure.axis_names))
        self.points = points
        self.structure = structure
        self.metadata = frozendict({} if metadata is None else metadata)

    def __getitem__(self, key: str) -> PyTree[cx.AxisArray]:
        return self.points[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.points)

    def __len__(self) -> int:
        return len(self.points)


class GridBatch(StrictModule, Mapping[str, PyTree[cx.AxisArray]]):  # ty: ignore[incompatible-method-override]
    r"""A batch that separates coordinate axes for selected geometry labels.

    For some geometries it is efficient to sample each coordinate axis independently,
    e.g. draw $(x_1,\dots,x_{n_1})$ and $(y_1,\dots,y_{n_2})$ separately and evaluate
    on the implied grid.

    A `GridBatch` stores:
    - `coord_axes_by_label`: which named axes correspond to each coordinate component,
      e.g. `("x0", "x1")` for a 2D geometry label.
    - `coord_mask_by_label`: a mask `phydrax.axes.AxisArray` that can be used to exclude
      coordinate combinations outside an irregular geometry (e.g. AABB grid masking).
    - `coord_geometry_weight_by_label`: optional non-negative numerical geometry
      corrections over the same logical axes as each coordinate mask.
    - `dense_structure`: a normal `SampleLayout` for any remaining (non-separable)
      labels sampled in paired blocks.
    """

    points: Points
    dense_structure: SampleLayout
    coord_axes_by_label: frozendict[str, tuple[str, ...]]
    coord_mask_by_label: frozendict[str, cx.AxisArray]
    coord_geometry_weight_by_label: frozendict[str, cx.AxisArray]
    coord_geometry_order_by_label: frozendict[str, int]
    axis_discretization_by_axis: frozendict[str, AxisDiscretization]

    def __init__(
        self,
        points: Points,
        *,
        dense_structure: SampleLayout,
        coord_axes_by_label: frozendict[str, tuple[str, ...]]
        | Mapping[str, tuple[str, ...]],
        coord_mask_by_label: frozendict[str, cx.AxisArray] | Mapping[str, cx.AxisArray],
        coord_geometry_weight_by_label: frozendict[str, cx.AxisArray]
        | Mapping[str, cx.AxisArray]
        | None = None,
        coord_geometry_order_by_label: frozendict[str, int]
        | Mapping[str, int]
        | None = None,
        axis_discretization_by_axis: frozendict[str, AxisDiscretization]
        | Mapping[str, AxisDiscretization]
        | None = None,
    ) -> None:
        """Construct a coordinate-separable batch of points."""
        if dense_structure.axis_names is None:
            raise ValueError(
                "GridBatch requires a canonicalized dense_structure (axis_names set)."
            )

        axes_by_label = frozendict(coord_axes_by_label)
        mask_by_label = frozendict(coord_mask_by_label)
        disc_by_axis = frozendict(axis_discretization_by_axis or {})
        geometry_weight_by_label = frozendict(coord_geometry_weight_by_label or {})
        geometry_order_by_label = frozendict(coord_geometry_order_by_label or {})

        allowed_sep: set[str] = set()
        for lbl, axes in axes_by_label.items():
            _validate_label(lbl)
            for ax in axes:
                if not ax.startswith(_SEP_AXIS_PREFIX):
                    raise ValueError(
                        f"Invalid coord-separable axis name {ax!r}. Must start with {_SEP_AXIS_PREFIX!r}."
                    )
                allowed_sep.add(ax)

            if lbl not in points:
                raise KeyError(f"Missing coord-separable label {lbl!r} in points.")
            if lbl not in mask_by_label:
                raise KeyError(f"Missing coord-separable mask for label {lbl!r}.")

            x = points[lbl]
            if not isinstance(x, tuple):
                raise TypeError(
                    f"GridBatch expects points[{lbl!r}] to be a tuple of phydrax.axes.AxisArray axes."
                )
            if len(x) != len(axes):
                raise ValueError(
                    f"GridBatch points[{lbl!r}] has {len(x)} axis arrays but coord_axes_by_label declares {len(axes)}."
                )
            for field, ax_name in zip(x, axes, strict=True):
                if not isinstance(field, cx.AxisArray):
                    raise TypeError(
                        f"GridBatch expects points[{lbl!r}] entries to be phydrax.axes.AxisArray."
                    )
                if field.dims != (ax_name,):
                    raise ValueError(
                        f"GridBatch expects points[{lbl!r}] axis to have dims ({ax_name!r},), got {field.dims}."
                    )

            mask = mask_by_label[lbl]
            if not isinstance(mask, cx.AxisArray):
                raise TypeError(
                    f"GridBatch mask for {lbl!r} must be a phydrax.axes.AxisArray."
                )
            if mask.dims != axes:
                raise ValueError(
                    f"GridBatch mask for {lbl!r} must have dims {axes}, got {mask.dims}."
                )
            geometry_weight = geometry_weight_by_label.get(lbl)
            if geometry_weight is not None:
                if not isinstance(geometry_weight, cx.AxisArray):
                    raise TypeError(
                        f"GridBatch geometry weight for {lbl!r} must be a phydrax.axes.AxisArray."
                    )
                if geometry_weight.dims != axes:
                    raise ValueError(
                        f"GridBatch geometry weight for {lbl!r} must have dims {axes}, got {geometry_weight.dims}."
                    )
                if geometry_weight.data.shape != mask.data.shape:
                    raise ValueError(
                        f"GridBatch geometry weight for {lbl!r} must "
                        f"have shape {mask.data.shape}, got {geometry_weight.data.shape}."
                    )
                weight_data = jnp.asarray(geometry_weight.data, dtype=jnp.float64)
                if bool(jnp.any(~jnp.isfinite(weight_data))) or bool(
                    jnp.any(weight_data < 0.0)
                ):
                    raise ValueError(
                        "Coord-separable geometry weights must be finite and non-negative."
                    )

        if geometry_order_by_label.keys() != geometry_weight_by_label.keys():
            raise ValueError(
                "Coordinate geometry probe-order labels must match geometry-weight labels."
            )
        for label, order in geometry_order_by_label.items():
            if int(order) <= 0:
                raise ValueError(f"Geometry probe order for {label!r} must be positive.")
        unknown_geometry_weights = geometry_weight_by_label.keys() - axes_by_label.keys()
        if unknown_geometry_weights:
            raise ValueError(
                "Found geometry weights for unknown coord-separable labels "
                f"{tuple(sorted(unknown_geometry_weights))!r}."
            )
        for axis, disc in disc_by_axis.items():
            if axis not in allowed_sep:
                raise ValueError(
                    "Found discretization for unknown coord-separable axis "
                    f"{axis!r}. Allowed: {tuple(sorted(allowed_sep))!r}."
                )
            if not isinstance(disc, AxisDiscretization):
                raise TypeError(
                    f"axis_discretization_by_axis[{axis!r}] must be an AxisDiscretization."
                )

        _validate_reserved_axes(
            points, allowed_axes=frozenset(dense_structure.axis_names)
        )
        _validate_reserved_sep_axes(points, allowed_axes=frozenset(allowed_sep))

        self.points = points
        self.dense_structure = dense_structure
        self.coord_axes_by_label = axes_by_label
        self.coord_mask_by_label = mask_by_label
        self.axis_discretization_by_axis = disc_by_axis
        self.coord_geometry_weight_by_label = geometry_weight_by_label
        self.coord_geometry_order_by_label = geometry_order_by_label

    def __getitem__(self, key: str) -> PyTree[cx.AxisArray]:
        return self.points[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.points)

    def __len__(self) -> int:
        return len(self.points)


__all__ = [
    "AxisSampling",
    "GridBatch",
    "GridSampling",
    "NumPoints",
    "PointBatch",
    "SamplingPlan",
    "PointSampling",
    "Points",
    "SampleLayout",
    "_axis_name_for_coord",
]
