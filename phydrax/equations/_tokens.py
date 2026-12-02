#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from phydrax.units import DIMENSIONLESS, DimensionSignature

from .._strict import StrictModule
from ._ir import PDEProblemIR
from ._serialize import _canonical_expression, _literal_from_dict, pde_ir_hash
from ._validate import validate_pde_ir


PDE_TOKEN_KINDS = (
    "padding",
    "coordinate",
    "field",
    "parameter",
    "region",
    "equation",
    "condition",
    "expression",
    "attribute",
)
PDE_OPERATOR_VOCABULARY = (
    "none",
    "constant",
    "coordinate",
    "field",
    "parameter",
    "add",
    "multiply",
    "divide",
    "negate",
    "power",
    "sin",
    "cos",
    "exp",
    "log",
    "sqrt",
    "component",
    "dot",
    "derivative",
    "gradient",
    "divergence",
    "curl",
    "laplacian",
    "integral",
    "exterior_derivative",
    "codifferential",
    "hodge_star",
    "wedge",
    "interior_product",
    "lie_derivative",
    "trace",
)
PDE_TOKEN_ATTRIBUTES = (
    "none",
    "coordinate_space",
    "coordinate_time",
    "periodic",
    "bounds_absent",
    "lower_bound",
    "upper_bound",
    "representation_scalar",
    "representation_pseudoscalar",
    "representation_vector",
    "representation_pseudovector",
    "representation_tensor",
    "representation_pseudotensor",
    "coordinate_dependency",
    "scale",
    "component_name",
    "parameter_value_absent",
    "parameter_scalar_value",
    "parameter_component_value",
    "functional",
    "region_interior",
    "region_boundary",
    "region_interface",
    "region_initial",
    "region_coordinate",
    "region_component_absent",
    "region_component",
    "condition_initial",
    "condition_boundary",
    "condition_interface",
    "condition_region",
    "condition_coordinate_absent",
    "condition_coordinate",
    "order",
    "axis",
    "nondimensionalization",
    "form_absent",
    "form_dimension",
    "form_degree",
    "form_twist_untwisted",
    "form_twist_twisted",
    "form_fiber_rank",
    "form_fiber_extent",
    "form_ambient_dimension",
    "form_proxy_scalar",
    "form_proxy_circulation",
    "form_proxy_flux",
    "form_proxy_density",
    "form_proxy_components",
    "product_scalar",
    "product_matrix",
)
_KIND_INDEX = {name: index for index, name in enumerate(PDE_TOKEN_KINDS)}
_OPERATOR_INDEX = {name: index for index, name in enumerate(PDE_OPERATOR_VOCABULARY)}
_ATTRIBUTE_INDEX = {name: index for index, name in enumerate(PDE_TOKEN_ATTRIBUTES)}


class PDETokenBatch(StrictModule):
    """Dense neural projection with explicit dimension-basis identity."""

    kind: Array
    operator: Array
    attribute: Array
    symbol: Array
    scalar: Array
    dimension: Array
    slot: Array
    parent: Array
    depth: Array
    mask: Array
    dimension_basis: tuple[str, ...] = eqx.field(static=True)
    symbol_vocabulary: tuple[str, ...] = eqx.field(static=True)
    canonical_hashes: tuple[str, ...] = eqx.field(static=True)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return tuple(self.mask.shape[:-1])

    @property
    def max_tokens(self) -> int:
        return self.mask.shape[-1]


def _dimension(
    signature: DimensionSignature,
    basis: tuple[str, ...],
    /,
) -> tuple[float, ...]:
    unknown = {axis for axis, _, _ in signature.terms} - set(basis)
    if unknown:
        raise ValueError(f"PDE token dimension basis is missing axes {sorted(unknown)}.")
    return tuple(float(signature.exponent(axis)) for axis in basis)


def _symbol_vocabulary(problem: PDEProblemIR, /) -> tuple[str, ...]:
    names = {""}
    names.update(item.name for item in problem.coordinates)
    names.update(item.name for item in problem.fields)
    names.update(item.name for item in problem.parameters)
    names.update(item.name for item in problem.regions)
    names.update(item.name for item in problem.equations)
    names.update(item.name for item in problem.conditions)
    names.update(item.component for item in problem.regions if item.component is not None)
    names.update(
        component_name
        for item in problem.fields
        for component_name in item.component_names
    )
    names.update(name for name, _ in problem.nondimensionalization)
    return tuple(sorted(names))


type _PDETokenRow = tuple[int, int, int, int, float, tuple[float, ...], int, int, int]


class _PDETokenWriter:
    """Assign token indices and emit expression subtrees in canonical order."""

    __slots__ = ("basis", "rows", "symbols")

    def __init__(self, basis: tuple[str, ...], vocabulary: tuple[str, ...], /) -> None:
        self.basis = basis
        self.rows: list[_PDETokenRow] = []
        self.symbols = {name: index for index, name in enumerate(vocabulary)}

    def append(
        self,
        kind: str,
        /,
        *,
        operator: str = "none",
        attribute: str = "none",
        symbol: str = "",
        scalar: float = 0.0,
        dimension: DimensionSignature = DIMENSIONLESS,
        slot: int = -1,
        parent: int = -1,
        depth: int = 0,
    ) -> int:
        index = len(self.rows)
        self.rows.append(
            (
                _KIND_INDEX[kind],
                _OPERATOR_INDEX[operator],
                _ATTRIBUTE_INDEX[attribute],
                self.symbols[symbol],
                float(scalar),
                _dimension(dimension, self.basis),
                int(slot),
                int(parent),
                int(depth),
            )
        )
        return index

    def append_attribute(
        self,
        attribute: str,
        /,
        *,
        parent: int,
        depth: int,
        symbol: str = "",
        scalar: float = 0.0,
        slot: int = -1,
    ) -> None:
        self.append(
            "attribute",
            attribute=attribute,
            symbol=symbol,
            scalar=scalar,
            slot=slot,
            parent=parent,
            depth=depth,
        )

    def append_expression(
        self,
        expression: dict[str, Any],
        /,
        *,
        parent: int,
        depth: int,
        slot: int,
    ) -> None:
        symbol = (
            expression.get("symbol")
            or expression.get("coordinate")
            or expression.get("region")
            or ""
        )
        raw_value = expression.get("value", 0.0)
        index = self.append(
            "expression",
            operator=expression["op"],
            symbol=symbol,
            scalar=float(_literal_from_dict(raw_value)),
            dimension=(
                DIMENSIONLESS
                if "dimension" not in expression
                else DimensionSignature.from_dict(expression["dimension"])
            ),
            slot=slot,
            parent=parent,
            depth=depth,
        )
        if expression["op"] == "derivative" or "order" in expression:
            self.append_attribute(
                "order",
                parent=index,
                depth=depth + 1,
                scalar=float(expression.get("order", 1)),
            )
        if "axis" in expression:
            self.append_attribute(
                "axis",
                parent=index,
                depth=depth + 1,
                scalar=float(expression["axis"]),
            )
        if expression["op"] == "wedge":
            self.append_attribute(
                f"product_{expression['product']}",
                parent=index,
                depth=depth + 1,
            )
        commutative = expression["op"] in ("add", "multiply")
        for argument_slot, argument in enumerate(expression.get("args", ())):
            self.append_expression(
                argument,
                parent=index,
                depth=depth + 1,
                slot=-1 if commutative else argument_slot,
            )


def _append_pde_coordinate_and_field_tokens(
    problem: PDEProblemIR, writer: _PDETokenWriter, /
) -> None:
    """Declare field representation and the coordinates on which it depends."""
    append = writer.append
    append_attribute = writer.append_attribute
    for coordinate in sorted(problem.coordinates, key=lambda item: item.name):
        root = append(
            "coordinate",
            symbol=coordinate.name,
            scalar=coordinate.size,
            dimension=coordinate.dimension,
        )
        append_attribute(
            f"coordinate_{coordinate.kind}",
            parent=root,
            depth=1,
        )
        append_attribute(
            "periodic",
            parent=root,
            depth=1,
            scalar=float(coordinate.periodic),
        )
        if coordinate.bounds is None:
            append_attribute("bounds_absent", parent=root, depth=1)
        else:
            append_attribute(
                "lower_bound",
                parent=root,
                depth=1,
                scalar=coordinate.bounds[0],
            )
            append_attribute(
                "upper_bound",
                parent=root,
                depth=1,
                scalar=coordinate.bounds[1],
            )
    for field in sorted(problem.fields, key=lambda item: item.name):
        root = append(
            "field",
            symbol=field.name,
            scalar=field.components,
            dimension=field.dimension,
        )
        append_attribute(
            f"representation_{field.representation}",
            parent=root,
            depth=1,
        )
        if field.form is None:
            append_attribute("form_absent", parent=root, depth=1)
        else:
            form_type = field.form.form_type
            append_attribute(
                "form_dimension", parent=root, depth=1, scalar=form_type.dimension
            )
            append_attribute("form_degree", parent=root, depth=1, scalar=form_type.degree)
            append_attribute(f"form_twist_{form_type.twist}", parent=root, depth=1)
            append_attribute(
                "form_fiber_rank",
                parent=root,
                depth=1,
                scalar=len(form_type.fiber_shape),
            )
            for slot, extent in enumerate(form_type.fiber_shape):
                append_attribute(
                    "form_fiber_extent",
                    parent=root,
                    depth=1,
                    scalar=extent,
                    slot=slot,
                )
            append_attribute(
                "form_ambient_dimension",
                parent=root,
                depth=1,
                scalar=form_type.ambient_dimension,
            )
            append_attribute(f"form_proxy_{field.form.proxy}", parent=root, depth=1)
        for slot, coordinate in enumerate(field.coordinates):
            append_attribute(
                "coordinate_dependency",
                parent=root,
                depth=1,
                symbol=coordinate,
                slot=slot,
            )
        for slot, scale in enumerate(field.scale):
            append_attribute(
                "scale",
                parent=root,
                depth=1,
                scalar=scale,
                slot=slot,
            )
        for slot, component_name in enumerate(field.component_names):
            append_attribute(
                "component_name",
                parent=root,
                depth=1,
                symbol=component_name,
                slot=slot,
            )


def _append_pde_parameter_and_region_tokens(
    problem: PDEProblemIR, writer: _PDETokenWriter, /
) -> None:
    """Bind parameter values and the named regions used by statements."""
    append = writer.append
    append_attribute = writer.append_attribute
    for parameter in sorted(problem.parameters, key=lambda item: item.name):
        root = append(
            "parameter",
            symbol=parameter.name,
            scalar=parameter.components,
            dimension=parameter.dimension,
        )
        if parameter.value is None:
            append_attribute("parameter_value_absent", parent=root, depth=1)
        elif isinstance(parameter.value, (int, float)):
            append_attribute(
                "parameter_scalar_value",
                parent=root,
                depth=1,
                scalar=parameter.value,
            )
        else:
            for slot, value in enumerate(parameter.value):
                append_attribute(
                    "parameter_component_value",
                    parent=root,
                    depth=1,
                    scalar=value,
                    slot=slot,
                )
        for slot, scale in enumerate(parameter.scale):
            append_attribute(
                "scale",
                parent=root,
                depth=1,
                scalar=scale,
                slot=slot,
            )
        append_attribute(
            "functional",
            parent=root,
            depth=1,
            scalar=float(parameter.functional),
        )
    for region in sorted(problem.regions, key=lambda item: item.name):
        root = append(
            "region",
            symbol=region.name,
            scalar=len(region.coordinates),
        )
        append_attribute(f"region_{region.kind}", parent=root, depth=1)
        for slot, coordinate in enumerate(region.coordinates):
            append_attribute(
                "region_coordinate",
                parent=root,
                depth=1,
                symbol=coordinate,
                slot=slot,
            )
        if region.component is None:
            append_attribute("region_component_absent", parent=root, depth=1)
        else:
            append_attribute(
                "region_component",
                parent=root,
                depth=1,
                symbol=region.component,
            )


def _append_pde_statements(problem: PDEProblemIR, writer: _PDETokenWriter, /) -> None:
    """Encode equations, conditions, and nondimensionalization after declarations."""
    append = writer.append
    append_attribute = writer.append_attribute
    append_expression = writer.append_expression
    for equation in sorted(problem.equations, key=lambda item: item.name):
        root = append("equation", symbol=equation.name)
        append_expression(
            _canonical_expression(equation.lhs),
            parent=root,
            depth=1,
            slot=0,
        )
        append_expression(
            _canonical_expression(equation.rhs),
            parent=root,
            depth=1,
            slot=1,
        )
    for condition in sorted(problem.conditions, key=lambda item: item.name):
        root = append("condition", symbol=condition.name)
        append_attribute(f"condition_{condition.kind}", parent=root, depth=1)
        append_attribute(
            "condition_region",
            parent=root,
            depth=1,
            symbol=condition.region,
        )
        if condition.coordinate is None:
            append_attribute(
                "condition_coordinate_absent",
                parent=root,
                depth=1,
            )
        else:
            append_attribute(
                "condition_coordinate",
                parent=root,
                depth=1,
                symbol=condition.coordinate,
            )
        append_expression(
            _canonical_expression(condition.expression),
            parent=root,
            depth=1,
            slot=0,
        )
        append_expression(
            _canonical_expression(condition.target),
            parent=root,
            depth=1,
            slot=1,
        )
    for name, scale in sorted(problem.nondimensionalization):
        append(
            "attribute",
            attribute="nondimensionalization",
            symbol=name,
            scalar=scale,
        )


def tokenize_pde_ir(
    problem: PDEProblemIR,
    /,
    *,
    dimension_basis: Sequence[str],
    max_tokens: int | None = None,
) -> PDETokenBatch:
    """Encode a PDE using an explicit deterministic dense dimension basis."""
    validate_pde_ir(problem)
    basis = tuple(dimension_basis)
    if any(not isinstance(axis, str) for axis in basis):
        raise TypeError("PDE token dimension basis entries must be strings.")
    if len(set(basis)) != len(basis) or any(not axis for axis in basis):
        raise ValueError(
            "PDE token dimension basis entries must be non-empty and unique."
        )
    rank = len(basis)
    vocabulary = _symbol_vocabulary(problem)
    writer = _PDETokenWriter(basis, vocabulary)
    _append_pde_coordinate_and_field_tokens(problem, writer)
    _append_pde_parameter_and_region_tokens(problem, writer)
    _append_pde_statements(problem, writer)
    rows = writer.rows

    count = len(rows)
    capacity = count if max_tokens is None else int(max_tokens)
    if capacity < count:
        raise ValueError(
            f"PDE token count {count} exceeds requested max_tokens {capacity}."
        )
    if capacity <= 0:
        raise ValueError("PDE token capacity must be positive.")
    padding = capacity - count
    dimensions = jnp.asarray(
        [row[5] for row in rows] + [(0.0,) * rank] * padding,
        dtype=jnp.float64,
    ).reshape((capacity, rank))

    def column(index: int, dtype: Any, padding_value: int | float = 0) -> Array:
        values = [row[index] for row in rows] + [padding_value] * padding
        return jnp.asarray(values, dtype=dtype)

    return PDETokenBatch(
        kind=column(0, jnp.int32),
        operator=column(1, jnp.int32),
        attribute=column(2, jnp.int32),
        symbol=column(3, jnp.int32),
        scalar=column(4, float),
        dimension=dimensions,
        slot=column(6, jnp.int32, -1),
        parent=column(7, jnp.int32, -1),
        depth=column(8, jnp.int32),
        mask=jnp.arange(capacity) < count,
        dimension_basis=basis,
        symbol_vocabulary=vocabulary,
        canonical_hashes=(pde_ir_hash(problem),),
    )


def pad_pde_tokens(tokens: PDETokenBatch, max_tokens: int, /) -> PDETokenBatch:
    """Right-pad a token batch without changing valid token indices or parents."""
    capacity = int(max_tokens)
    if capacity < tokens.max_tokens:
        raise ValueError("Cannot pad PDE tokens to a smaller capacity.")
    amount = capacity - tokens.max_tokens
    if amount == 0:
        return tokens

    def pad(array: Array, value: int | float | bool = 0) -> Array:
        widths = [(0, 0)] * array.ndim
        widths[-1] = (0, amount)
        return jnp.pad(array, tuple(widths), constant_values=value)

    dimension_widths = [(0, 0)] * tokens.dimension.ndim
    dimension_widths[-2] = (0, amount)
    return replace(
        tokens,
        kind=pad(tokens.kind),
        operator=pad(tokens.operator),
        attribute=pad(tokens.attribute),
        symbol=pad(tokens.symbol),
        scalar=pad(tokens.scalar),
        dimension=jnp.pad(
            tokens.dimension,
            tuple(dimension_widths),
            constant_values=0.0,
        ),
        slot=pad(tokens.slot, -1),
        parent=pad(tokens.parent, -1),
        depth=pad(tokens.depth),
        mask=pad(tokens.mask, False),
    )


def stack_pde_tokens(tokens: tuple[PDETokenBatch, ...], /) -> PDETokenBatch:
    """Stack token batches only when their explicit dimension bases match."""
    if not tokens:
        raise ValueError("stack_pde_tokens requires at least one token batch.")
    capacity = max(item.max_tokens for item in tokens)
    padded = tuple(pad_pde_tokens(item, capacity) for item in tokens)
    vocabulary = tuple(
        sorted({symbol for item in padded for symbol in item.symbol_vocabulary})
    )
    merged_symbols = {name: index for index, name in enumerate(vocabulary)}
    basis = padded[0].dimension_basis
    if any(item.dimension_basis != basis for item in padded[1:]):
        raise ValueError(
            "Stacked PDE token batches must share an identical dimension basis."
        )

    def remap_symbols(item: PDETokenBatch) -> Array:
        remapping = jnp.asarray(
            [merged_symbols[name] for name in item.symbol_vocabulary],
            dtype=jnp.int32,
        )
        return remapping[item.symbol]

    return PDETokenBatch(
        kind=jnp.stack(tuple(item.kind for item in padded)),
        operator=jnp.stack(tuple(item.operator for item in padded)),
        attribute=jnp.stack(tuple(item.attribute for item in padded)),
        symbol=jnp.stack(tuple(remap_symbols(item) for item in padded)),
        scalar=jnp.stack(tuple(item.scalar for item in padded)),
        dimension=jnp.stack(tuple(item.dimension for item in padded)),
        slot=jnp.stack(tuple(item.slot for item in padded)),
        parent=jnp.stack(tuple(item.parent for item in padded)),
        depth=jnp.stack(tuple(item.depth for item in padded)),
        mask=jnp.stack(tuple(item.mask for item in padded)),
        dimension_basis=basis,
        symbol_vocabulary=vocabulary,
        canonical_hashes=tuple(
            hash_value for item in padded for hash_value in item.canonical_hashes
        ),
    )


__all__ = [
    "PDE_OPERATOR_VOCABULARY",
    "PDE_TOKEN_ATTRIBUTES",
    "PDE_TOKEN_KINDS",
    "PDETokenBatch",
    "pad_pde_tokens",
    "stack_pde_tokens",
    "tokenize_pde_ir",
]
