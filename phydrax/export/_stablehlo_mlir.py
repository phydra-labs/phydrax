#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Shared StableHLO MLIR AST lowering, precision admission, and complex adapters.

All MLIR inspection and rewriting in this module operates directly on parsed
``jax.extend.mlir.ir`` AST objects (never textual regex patching over printed
MLIR) and verifies IR integrity via ``module.operation.verify()`` before
returning.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, assert_never, final, Literal, Protocol

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as hlo

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse


type ComplexBoundaryMode = Literal["refuse", "split-real-imag"]
"""Boundary handling mode for complex-valued tensors during export."""

type ExportSpecRole = Literal["input", "output", "internal"]
"""Role of one tensor specification in export precision admission."""


_MLIR_ELEMENT_DTYPES: dict[str, str] = {
    "i1": "bool",
    "i8": "int8",
    "si8": "int8",
    "i16": "int16",
    "si16": "int16",
    "i32": "int32",
    "si32": "int32",
    "i64": "int64",
    "si64": "int64",
    "ui8": "uint8",
    "ui16": "uint16",
    "ui32": "uint32",
    "ui64": "uint64",
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "f64": "float64",
    "complex<f32>": "complex64",
    "complex<f64>": "complex128",
}

_COMPLEX_TO_REAL_DTYPE: dict[str, str] = {
    "complex64": "float32",
    "complex128": "float64",
}


class OpaquePluginBinding(Protocol):
    """Structural contract for mapping one ``stablehlo.custom_call`` to a plugin op."""

    @property
    def custom_call_target(self) -> str: ...

    @property
    def dso_path(self) -> str: ...

    @property
    def plugin_name(self) -> str: ...

    @property
    def plugin_version(self) -> str: ...

    @property
    def plugin_namespace(self) -> str: ...

    @property
    def creator_func(self) -> str: ...

    @property
    def creator_params(self) -> tuple[tuple[str, Any], ...]: ...

    @property
    def backend_config_key(self) -> str | None: ...


@jax.jit
def _dialect_probe() -> jax.Array:
    return jnp.zeros((), dtype=jnp.float32)


def stablehlo_ir_context(*, allow_unregistered_dialects: bool = False) -> ir.Context:
    """Return a fresh MLIR context with every dialect JAX StableHLO export uses."""
    module = _dialect_probe.lower().compiler_ir("stablehlo")
    if module is None:
        raise RuntimeError("JAX produced no StableHLO module for the dialect context.")
    context = module.context
    if allow_unregistered_dialects:
        context.allow_unregistered_dialects = True
    return context


def _normalize_export_input(value: Any, /) -> Any:
    dtype = getattr(value, "dtype", None)
    if dtype is not None and jax.dtypes.canonicalize_dtype(dtype) != dtype:
        raise ValueError(
            f"Export input dtype {dtype} is disabled by the current JAX precision "
            "configuration (silent narrowing is forbidden)."
        )
    if isinstance(value, jax.ShapeDtypeStruct):
        return value
    array = jnp.asarray(value)
    if dtype is not None and array.dtype != dtype:
        raise ValueError(
            f"Export input dtype {dtype} became {array.dtype} "
            "(silent narrowing is forbidden)."
        )
    return array


def export_stablehlo_module(
    fn: Callable[..., Any] | jax.stages.Wrapped,
    inputs: Sequence[Any],
    /,
    *,
    disabled_checks: Sequence[jax.export.DisabledSafetyCheck] = (),
    platforms: Sequence[str] | None = None,
) -> jax.export.Exported:
    """Lower a deterministic JAX callable and input specs to a StableHLO export."""
    if not callable(fn):
        raise TypeError(
            f"StableHLO export requires a callable function; got {type(fn).__name__}."
        )
    normalized_inputs = tuple(_normalize_export_input(value) for value in inputs)
    if not normalized_inputs:
        raise ValueError("StableHLO export requires at least one input specification.")
    wrapped = fn if isinstance(fn, jax.stages.Wrapped) else jax.jit(fn, keep_unused=True)
    return jax.export.export(
        wrapped,
        platforms=None if platforms is None else tuple(platforms),
        disabled_checks=tuple(disabled_checks),
    )(*normalized_inputs)


def canonical_dtype_name(dtype: Any, /) -> str:
    """Return the canonical Phydrax/NumPy/JAX dtype name (including ``bfloat16``)."""
    resolved = jnp.dtype(dtype)
    return str(resolved.name)


def _canonical_shape(shape: Sequence[Any], name: str, /) -> tuple[int, ...]:
    dims: list[int] = []
    for extent in shape:
        if isinstance(extent, bool) or not isinstance(extent, int):
            raise TypeError(f"{name} dimensions must be integers; got {extent!r}.")
        if extent < 0:
            raise ValueError(f"{name} dimensions must be non-negative; got {extent}.")
        dims.append(extent)
    return tuple(dims)


def _canonical_names(
    names: Sequence[str] | None,
    count: int,
    prefix: str,
    label: str,
    /,
) -> tuple[str, ...]:
    if names is None:
        return tuple(f"{prefix}_{index}" for index in range(count))
    resolved = tuple(str(name) for name in names)
    if len(resolved) != count or any(not name for name in resolved):
        raise ValueError(f"{label} must name every tensor exactly once.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{label} must be unique.")
    return resolved


# ---------------------------------------------------------------------------
# Shared StableHLO AST scatter / gather legalization (used by IREE & others)
# ---------------------------------------------------------------------------


def _ranked(value: ir.Value, role: str, /) -> ir.RankedTensorType:
    try:
        return ir.RankedTensorType(value.type)
    except ValueError as error:
        raise ValueError(f"StableHLO legalization refuses an unranked {role}.") from error


def _static_shape(kind: ir.RankedTensorType, role: str, /) -> list[int]:
    if not kind.has_static_shape:
        raise ValueError(f"StableHLO legalization requires a static {role} shape here.")
    return list(kind.shape)


def _inverse_permutation(permutation: Sequence[int], /) -> list[int]:
    inverse = [0] * len(permutation)
    for position, axis in enumerate(permutation):
        inverse[axis] = position
    return inverse


def _transposed(value: ir.Value, permutation: Sequence[int], /) -> ir.Value:
    """Exact transpose that keeps a transposed broadcast one broadcast."""
    order = list(permutation)
    if order == list(range(len(order))):
        return value
    owner = value.owner
    if (
        not isinstance(owner, ir.Block)
        and owner.operation.name == "stablehlo.broadcast_in_dim"
    ):
        broadcast = owner.operation
        position = _inverse_permutation(order)
        dimensions = [
            position[axis]
            for axis in ir.DenseI64ArrayAttr(broadcast.attributes["broadcast_dimensions"])
        ]
        if dimensions == sorted(dimensions):
            kind = ir.RankedTensorType(value.type)
            return hlo.BroadcastInDimOp(
                ir.RankedTensorType.get(
                    [kind.shape[axis] for axis in order], kind.element_type
                ),
                broadcast.operands[0],
                ir.DenseI64ArrayAttr.get(dimensions),
            ).result
    return hlo.TransposeOp(value, ir.DenseI64ArrayAttr.get(order)).result


def _integer_splat(kind: ir.RankedTensorType, value: int, /) -> ir.Value:
    return hlo.ConstantOp(
        ir.DenseElementsAttr.get_splat(kind, ir.IntegerAttr.get(kind.element_type, value))
    ).result


def _integer_vector(values: Sequence[int], element: ir.Type, /) -> ir.Value:
    integer = ir.IntegerType(element)
    dtype = np.dtype(f"{'u' if integer.is_unsigned else 'i'}{integer.width // 8}")
    return hlo.ConstantOp(
        ir.DenseElementsAttr.get(
            np.asarray(values, dtype=dtype),
            type=ir.RankedTensorType.get([len(values)], element),
        )
    ).result


def _index_compare(lhs: ir.Value, rhs: ir.Value, direction: str, /) -> ir.Value:
    element = ir.IntegerType(ir.RankedTensorType(lhs.type).element_type)
    return hlo.CompareOp(
        lhs,
        rhs,
        hlo.ComparisonDirectionAttr.get(direction),
        compare_type=hlo.ComparisonTypeAttr.get(
            "UNSIGNED" if element.is_unsigned else "SIGNED"
        ),
    ).result


def _clamp_gather_indices(operation: ir.Operation, /) -> None:
    """Clamp gather start indices exactly as StableHLO specifies, in place."""
    numbers = hlo.GatherDimensionNumbers(operation.attributes["dimension_numbers"])
    starts = list(numbers.start_index_map)
    vector = int(numbers.index_vector_dim)
    sizes = list(ir.DenseI64ArrayAttr(operation.attributes["slice_sizes"]))
    operand = _static_shape(
        _ranked(operation.operands[0], "gather operand"), "gather operand"
    )
    indices = operation.operands[1]
    kind = _ranked(indices, "gather index")
    _static_shape(kind, "gather index")
    limits = [operand[axis] - sizes[axis] for axis in starts]
    with ir.InsertionPoint(operation):
        upper = (
            _integer_splat(kind, limits[0])
            if vector == kind.rank
            else hlo.BroadcastInDimOp(
                kind,
                _integer_vector(limits, kind.element_type),
                ir.DenseI64ArrayAttr.get([vector]),
            ).result
        )
        clamped = hlo.ClampOp(_integer_splat(kind, 0), indices, upper).result
    operation.operands[1] = clamped


def _within(indices: ir.Value, upper: Sequence[int], /) -> ir.Value:
    """``[batch...]`` truth of ``0 <= indices[..., k] <= upper[k]`` for all ``k``."""
    kind = _ranked(indices, "scatter index")
    shape = _static_shape(kind, "scatter index")
    inside = hlo.AndOp(
        _index_compare(indices, _integer_splat(kind, 0), "GE"),
        _index_compare(
            indices,
            hlo.BroadcastInDimOp(
                kind,
                _integer_vector(upper, kind.element_type),
                ir.DenseI64ArrayAttr.get([len(shape) - 1]),
            ).result,
            "LE",
        ),
    ).result
    column_type = ir.RankedTensorType.get(shape[:-1], ir.IntegerType.get_signless(1))
    columns = [
        hlo.ReshapeOp(
            column_type,
            hlo.SliceOp(
                inside,
                [0] * (len(shape) - 1) + [component],
                [*shape[:-1], component + 1],
                [1] * len(shape),
            ).result,
        ).result
        for component in range(shape[-1])
    ]
    valid = columns[0]
    for column in columns[1:]:
        valid = hlo.AndOp(valid, column).result
    return valid


def _broadcast_rows(valid: ir.Value, shape: Sequence[int], /) -> ir.Value:
    return hlo.BroadcastInDimOp(
        ir.RankedTensorType.get(list(shape), ir.IntegerType.get_signless(1)),
        valid,
        ir.DenseI64ArrayAttr.get(list(range(ir.RankedTensorType(valid.type).rank))),
    ).result


def _window_points(
    indices: ir.Value,
    windowed: Sequence[int],
    extents: Sequence[int],
    sizes: Sequence[int],
    batch_rank: int,
    /,
) -> ir.Value:
    """Expand window starts on scattered axes into per-point scatter indices."""
    kind = _ranked(indices, "scatter index")
    shape = _static_shape(kind, "scatter index")
    element = kind.element_type
    components = shape[-1]
    points_shape = [*shape[:-1], *extents, components]
    points_type = ir.RankedTensorType.get(points_shape, element)
    component_type = ir.RankedTensorType.get([*points_shape[:-1], 1], element)
    starts = hlo.BroadcastInDimOp(
        points_type,
        indices,
        ir.DenseI64ArrayAttr.get([*range(batch_rank), len(points_shape) - 1]),
    ).result
    offsets = hlo.ConcatenateOp(
        [
            hlo.IotaOp(component_type, batch_rank + windowed.index(component)).result
            if component in windowed
            else _integer_splat(component_type, 0)
            for component in range(components)
        ],
        len(points_shape) - 1,
    ).result
    window_starts = _within(
        indices,
        [
            size - (extents[windowed.index(component)] if component in windowed else 1)
            for component, size in enumerate(sizes)
        ],
    )
    return hlo.SelectOp(
        _broadcast_rows(window_starts, points_shape),
        hlo.AddOp(starts, offsets).result,
        _integer_splat(points_type, max(sizes)),
    ).result


def _trash_row_points(indices: ir.Value, sizes: Sequence[int], /) -> ir.Value:
    """Redirect out-of-range point scatter indices to the trailing trash row."""
    kind = _ranked(indices, "scatter index")
    shape = _static_shape(kind, "scatter index")
    trash = hlo.BroadcastInDimOp(
        kind,
        _integer_vector([sizes[0], *([0] * (len(sizes) - 1))], kind.element_type),
        ir.DenseI64ArrayAttr.get([len(shape) - 1]),
    ).result
    valid = _within(indices, [size - 1 for size in sizes])
    return hlo.SelectOp(_broadcast_rows(valid, shape), indices, trash).result


def _splat_scalar(value: ir.Value, /) -> ir.Value | None:
    """Rank-0 value that ``value`` broadcasts everywhere, or ``None``."""
    owner = value.owner
    if isinstance(owner, ir.Block):
        return None
    operation = owner.operation
    if operation.name == "stablehlo.constant":
        try:
            attribute = ir.DenseElementsAttr(operation.attributes["value"])
        except ValueError:
            return None
        if not attribute.is_splat:
            return None
        element = ir.RankedTensorType(value.type).element_type
        return hlo.ConstantOp(
            ir.DenseElementsAttr.get_splat(
                ir.RankedTensorType.get([], element), attribute.get_splat_value()
            )
        ).result
    if operation.name in ("stablehlo.broadcast_in_dim", "stablehlo.reshape"):
        source = operation.operands[0]
        if ir.RankedTensorType(source.type).rank == 0:
            return source
        return _splat_scalar(source)
    return None


def _with_trash_row(value: ir.Value, /) -> ir.Value:
    """``value`` with one appended trash row on axis 0; a splat stays a splat."""
    kind = ir.RankedTensorType(value.type)
    shape = list(kind.shape)
    scalar = _splat_scalar(value)
    if scalar is not None:
        return hlo.BroadcastInDimOp(
            ir.RankedTensorType.get([shape[0] + 1, *shape[1:]], kind.element_type),
            scalar,
            ir.DenseI64ArrayAttr.get([]),
        ).result
    row = hlo.SliceOp(value, [0] * len(shape), [1, *shape[1:]], [1] * len(shape))
    return hlo.ConcatenateOp([value, row.result], 0).result


def _canonicalize_scatter_indices(
    indices: ir.Value,
    vector: int,
    inserted: list[int],
    scattered: list[int],
    operand_batching: list[int],
    index_batching: list[int],
    /,
) -> tuple[ir.Value, int, list[int], list[int], bool]:
    """Normalize index vector axis and materialize batching/unindexed axes."""
    index_type = _ranked(indices, "scatter index")
    reordered = False
    if vector == index_type.rank:
        shape = _static_shape(index_type, "scatter index")
        indices = hlo.ReshapeOp(
            ir.RankedTensorType.get([*shape, 1], index_type.element_type), indices
        ).result
    elif vector != index_type.rank - 1:
        order = [axis for axis in range(index_type.rank) if axis != vector]
        indices = _transposed(indices, [*order, vector])
        index_batching = [order.index(axis) for axis in index_batching]
    vector = _ranked(indices, "scatter index").rank - 1
    unindexed = [
        axis
        for axis in inserted
        if axis not in scattered and axis not in operand_batching
    ]
    if operand_batching or unindexed:
        index_type = _ranked(indices, "scatter index")
        component = _static_shape(index_type, "scatter index")
        component[vector] = 1
        component_type = ir.RankedTensorType.get(component, index_type.element_type)
        indices = hlo.ConcatenateOp(
            [
                indices,
                *(hlo.IotaOp(component_type, axis).result for axis in index_batching),
                *(_integer_splat(component_type, 0) for _ in unindexed),
            ],
            vector,
        ).result
        scattered = [*scattered, *operand_batching, *unindexed]
        inserted = sorted({*inserted, *operand_batching})
        reordered = reordered or bool(operand_batching)
    return indices, vector, inserted, scattered, reordered


def _restore_scatter_results(
    operation: ir.Operation,
    destinations: Sequence[ir.Value],
    permuted_inputs: Sequence[ir.Value],
    operand_order: Sequence[int],
    /,
) -> None:
    """Slice off any trash row and restore original operand axis order."""
    restore = _inverse_permutation(operand_order)
    with ir.InsertionPoint.after(operation):
        for result, destination, value in zip(
            operation.results, destinations, permuted_inputs, strict=True
        ):
            result.set_type(destination.type)
            shape = list(ir.RankedTensorType(value.type).shape)
            kept = (
                result
                if destination == value
                else hlo.SliceOp(result, [0] * len(shape), shape, [1] * len(shape)).result
            )
            restored = _transposed(kept, restore)
            if restored != result:
                consumer = (kept if kept != result else restored).owner
                if isinstance(consumer, ir.Block):
                    raise RuntimeError(
                        "Internal invariant failed: restore has no producer."
                    )
                result.replace_all_uses_except(restored, consumer.operation)


def _legalize_scatter(operation: ir.Operation, /) -> None:
    """Rewrite one ``stablehlo.scatter`` into canonical point form, in place."""
    count = len(operation.results)
    inputs = list(operation.operands[:count])
    indices = operation.operands[count]
    updates = list(operation.operands[count + 1 :])
    numbers = hlo.ScatterDimensionNumbers(
        operation.attributes["scatter_dimension_numbers"]
    )
    window = list(numbers.update_window_dims)
    inserted = list(numbers.inserted_window_dims)
    operand_batching = list(numbers.input_batching_dims)
    index_batching = list(numbers.scatter_indices_batching_dims)
    scattered = list(numbers.scattered_dims_to_operand_dims)
    vector = int(numbers.index_vector_dim)
    operand_shape = _static_shape(
        _ranked(inputs[0], "scatter operand"), "scatter operand"
    )
    operand_rank = len(operand_shape)
    update_shape = _static_shape(_ranked(updates[0], "scatter update"), "scatter update")
    update_rank = len(update_shape)
    with ir.InsertionPoint(operation):
        indices, vector, inserted, scattered, reordered = _canonicalize_scatter_indices(
            indices, vector, inserted, scattered, operand_batching, index_batching
        )
        operand_window = [axis for axis in range(operand_rank) if axis not in inserted]
        if len(operand_window) != len(window):
            raise ValueError(
                "Scatter window dimensions are inconsistent with its operand."
            )
        update_of = dict(zip(operand_window, window, strict=True))
        operand_order = [
            *scattered,
            *(axis for axis in range(operand_rank) if axis not in scattered),
        ]
        update_batch = [axis for axis in range(update_rank) if axis not in window]
        update_order = [
            *update_batch,
            *(update_of[axis] for axis in operand_order if axis not in inserted),
        ]
        canonical_inserted = sorted(operand_order.index(axis) for axis in inserted)
        windowed = [
            position
            for position in range(len(scattered))
            if position not in canonical_inserted
        ]
        batch_rank = len(update_batch)
        if windowed:
            extents = [
                update_shape[update_of[operand_order[position]]] for position in windowed
            ]
            indices = _window_points(
                indices,
                windowed,
                extents,
                [operand_shape[axis] for axis in operand_order[: len(scattered)]],
                batch_rank,
            )
            vector = batch_rank + len(windowed)
            batch_rank = vector
            canonical_inserted = sorted({*canonical_inserted, *windowed})
            reordered = True
        sizes = [operand_shape[axis] for axis in operand_order[: len(scattered)]]
        permuted_inputs = [_transposed(value, operand_order) for value in inputs]
        destinations = permuted_inputs
        if scattered:
            if 0 in operand_shape:
                raise ValueError(
                    "StableHLO scatter legalization refuses an empty scatter operand."
                )
            indices = _trash_row_points(indices, sizes)
            destinations = [_with_trash_row(value) for value in permuted_inputs]
            reordered = True
        fenced = hlo.OptimizationBarrierOp(
            [_transposed(value, update_order) for value in updates]
        ).results
    for index, value in enumerate(destinations):
        operation.operands[index] = value
    if reordered:
        operation.attributes["indices_are_sorted"] = ir.BoolAttr.get(False)
    operation.operands[count] = indices
    for index, value in enumerate(fenced):
        operation.operands[count + 1 + index] = value
    operation.attributes["scatter_dimension_numbers"] = hlo.ScatterDimensionNumbers.get(
        update_window_dims=list(range(batch_rank, update_rank)),
        inserted_window_dims=canonical_inserted,
        input_batching_dims=[],
        scatter_indices_batching_dims=[],
        scattered_dims_to_operand_dims=list(range(len(scattered))),
        index_vector_dim=vector,
    )
    _restore_scatter_results(operation, destinations, permuted_inputs, operand_order)


def legalize_stablehlo_scatters_and_gathers(mlir_text: str, /) -> str:
    """Rewrite scatters to point form and clamp gather starts via MLIR IR AST."""
    if not isinstance(mlir_text, str) or not mlir_text.strip():
        raise ValueError("mlir_text must be a non-empty MLIR module string.")
    with stablehlo_ir_context(), ir.Location.unknown():
        parsed = ir.Module.parse(mlir_text)
        rewrites: list[ir.Operation] = []

        def collect(operation: ir.Operation) -> ir.WalkResult:
            if operation.name in ("stablehlo.scatter", "stablehlo.gather"):
                rewrites.append(operation)
            return ir.WalkResult.ADVANCE

        parsed.operation.walk(collect)
        for operation in rewrites:
            if operation.name == "stablehlo.scatter":
                _legalize_scatter(operation)
            else:
                _clamp_gather_indices(operation)
        if not parsed.operation.verify():
            raise ValueError("Legalized StableHLO module failed MLIR verification.")
        return str(parsed)


# ---------------------------------------------------------------------------
# Precision Admission & PrecisionEvidenceEnvelope
# ---------------------------------------------------------------------------


@final
class ExportTensorSpec(StrictModule, NonTrainableState):
    """Canonical shape, dtype, and role description of one exported tensor."""

    name: str = eqx.field(static=True)
    role: ExportSpecRole = eqx.field(static=True)
    shape: tuple[int, ...] = eqx.field(static=True)
    dtype: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        shape: Sequence[int],
        dtype: Any,
        /,
        *,
        role: ExportSpecRole = "input",
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("ExportTensorSpec name must be a non-empty string.")
        parsed_role = parse(role, ExportSpecRole, "role")
        canonical_shape = _canonical_shape(shape, f"ExportTensorSpec {name!r} shape")
        dtype_name = canonical_dtype_name(dtype)
        self.name = name.strip()
        self.role = parsed_role
        self.shape = canonical_shape
        self.dtype = dtype_name


@final
class PrecisionEvidenceEnvelope(StrictModule, NonTrainableState):
    """Immutable precision admission evidence proving zero silent narrowing."""

    target_name: str = eqx.field(static=True)
    allowed_dtypes: tuple[str, ...] = eqx.field(static=True)
    observed_dtypes: tuple[str, ...] = eqx.field(static=True)
    rejected_dtypes: tuple[str, ...] = eqx.field(static=True)
    admitted: bool = eqx.field(static=True)
    silent_narrowing_refused: bool = eqx.field(static=True)
    envelope_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        target_name: str,
        allowed_dtypes: Sequence[str],
        observed_dtypes: Sequence[str],
        rejected_dtypes: Sequence[str],
        admitted: bool,
        silent_narrowing_refused: bool = True,
    ) -> None:
        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("target_name must be a non-empty string.")
        if not isinstance(admitted, bool):
            raise TypeError("admitted must be a bool.")
        if not isinstance(silent_narrowing_refused, bool):
            raise TypeError("silent_narrowing_refused must be a bool.")
        if not silent_narrowing_refused:
            raise ValueError(
                "PrecisionEvidenceEnvelope requires silent_narrowing_refused=True."
            )
        allowed = tuple(sorted({canonical_dtype_name(dt) for dt in allowed_dtypes}))
        observed = tuple(sorted({canonical_dtype_name(dt) for dt in observed_dtypes}))
        rejected = tuple(sorted({canonical_dtype_name(dt) for dt in rejected_dtypes}))
        if not allowed:
            raise ValueError("allowed_dtypes must be non-empty.")
        if admitted and rejected:
            raise ValueError(
                "PrecisionEvidenceEnvelope cannot be admitted when rejected_dtypes is non-empty."
            )
        if not admitted and not rejected:
            raise ValueError(
                "Refused PrecisionEvidenceEnvelope must record at least one rejected dtype."
            )
        if set(rejected) != set(observed).difference(allowed):
            raise ValueError(
                "Precision evidence must reject exactly the observed unsupported dtypes."
            )
        target = target_name.strip()
        self.target_name = target
        self.allowed_dtypes = allowed
        self.observed_dtypes = observed
        self.rejected_dtypes = rejected
        self.admitted = admitted
        self.silent_narrowing_refused = silent_narrowing_refused
        self.envelope_id = canonical_fingerprint(
            {
                "kind": "export-precision-evidence-envelope",
                "target_name": target,
                "allowed_dtypes": list(allowed),
                "observed_dtypes": list(observed),
                "rejected_dtypes": list(rejected),
                "admitted": admitted,
                "silent_narrowing_refused": silent_narrowing_refused,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "allowed_dtypes": list(self.allowed_dtypes),
            "observed_dtypes": list(self.observed_dtypes),
            "rejected_dtypes": list(self.rejected_dtypes),
            "admitted": self.admitted,
            "silent_narrowing_refused": self.silent_narrowing_refused,
            "envelope_id": self.envelope_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> PrecisionEvidenceEnvelope:
        expected = {
            "target_name",
            "allowed_dtypes",
            "observed_dtypes",
            "rejected_dtypes",
            "admitted",
            "silent_narrowing_refused",
            "envelope_id",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "PrecisionEvidenceEnvelope fields are not canonical; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        envelope = cls(
            target_name=str(value["target_name"]),
            allowed_dtypes=tuple(str(item) for item in value["allowed_dtypes"]),
            observed_dtypes=tuple(str(item) for item in value["observed_dtypes"]),
            rejected_dtypes=tuple(str(item) for item in value["rejected_dtypes"]),
            admitted=value["admitted"],
            silent_narrowing_refused=value["silent_narrowing_refused"],
        )
        if str(value["envelope_id"]) != envelope.envelope_id:
            raise ValueError("PrecisionEvidenceEnvelope envelope_id checksum mismatch.")
        return envelope


def _normalize_admission_spec(spec: Any, index: int, /) -> ExportTensorSpec:
    if isinstance(spec, ExportTensorSpec):
        return spec
    if isinstance(spec, (jax.ShapeDtypeStruct, jax.core.ShapedArray)):
        return ExportTensorSpec(f"tensor_{index}", spec.shape, spec.dtype, role="input")
    raise TypeError(
        "admit_export_dtypes expects ExportTensorSpec, ShapeDtypeStruct, or "
        f"ShapedArray items; got {type(spec).__name__}."
    )


def admit_export_dtypes(
    specs: Sequence[ExportTensorSpec | jax.ShapeDtypeStruct | jax.core.ShapedArray],
    allowed_dtypes: Sequence[Any],
    /,
    *,
    target_name: str,
) -> PrecisionEvidenceEnvelope:
    """Validate every tensor dtype against ``allowed_dtypes`` with zero silent narrowing."""
    if not isinstance(target_name, str) or not target_name.strip():
        raise ValueError("target_name must be a non-empty string.")
    allowed_set = frozenset(canonical_dtype_name(dt) for dt in allowed_dtypes)
    if not allowed_set:
        raise ValueError("allowed_dtypes must be non-empty.")
    normalized = tuple(
        _normalize_admission_spec(spec, index) for index, spec in enumerate(specs)
    )
    observed: set[str] = set()
    rejected: set[str] = set()
    offending: list[str] = []
    for spec in normalized:
        observed.add(spec.dtype)
        if spec.dtype not in allowed_set:
            rejected.add(spec.dtype)
            offending.append(f"{spec.role}:{spec.name} ({spec.dtype})")
    if rejected:
        rejected_list = ", ".join(sorted(rejected))
        allowed_list = ", ".join(sorted(allowed_set))
        offending_list = ", ".join(offending[:8])
        if len(offending) > 8:
            offending_list += f", ... (+{len(offending) - 8} more)"
        raise ValueError(
            f"Export target {target_name!r} refuses unsupported dtype(s) "
            f"[{rejected_list}] (silent narrowing is forbidden); offending tensors: "
            f"{offending_list}; allowed dtypes: [{allowed_list}]."
        )
    return PrecisionEvidenceEnvelope(
        target_name=target_name,
        allowed_dtypes=tuple(sorted(allowed_set)),
        observed_dtypes=tuple(sorted(observed)),
        rejected_dtypes=(),
        admitted=True,
        silent_narrowing_refused=True,
    )


def _record_mlir_shaped_type(
    mlir_type: ir.Type,
    label: str,
    specs: list[ExportTensorSpec],
    /,
) -> None:
    try:
        shaped = ir.ShapedType(mlir_type)
    except ValueError:
        return
    element_text = str(shaped.element_type)
    dtype_name = _MLIR_ELEMENT_DTYPES.get(element_text)
    if dtype_name is None:
        raise ValueError(
            f"StableHLO IR tensor {label!r} uses unsupported MLIR element type "
            f"{element_text!r}."
        )
    shape = tuple(int(dim) for dim in shaped.shape) if shaped.has_static_shape else ()
    specs.append(ExportTensorSpec(label, shape, dtype_name, role="internal"))


def collect_mlir_tensor_specs(
    mlir_text: str,
    /,
    *,
    allow_unregistered_dialects: bool = False,
) -> tuple[ExportTensorSpec, ...]:
    """Walk parsed MLIR AST and collect every tensor element type in the module."""
    if not isinstance(mlir_text, str) or not mlir_text.strip():
        raise ValueError("mlir_text must be a non-empty MLIR module string.")
    specs: list[ExportTensorSpec] = []
    with (
        stablehlo_ir_context(allow_unregistered_dialects=allow_unregistered_dialects),
        ir.Location.unknown(),
    ):
        parsed = ir.Module.parse(mlir_text)

        def visit(operation: ir.Operation) -> ir.WalkResult:
            op_name = operation.name
            for index, result in enumerate(operation.results):
                _record_mlir_shaped_type(result.type, f"{op_name}.result_{index}", specs)
            for region_index, region in enumerate(operation.regions):
                for block_index, block in enumerate(region.blocks):
                    for arg_index, argument in enumerate(block.arguments):
                        _record_mlir_shaped_type(
                            argument.type,
                            f"{op_name}.r{region_index}.b{block_index}.arg_{arg_index}",
                            specs,
                        )
            return ir.WalkResult.ADVANCE

        parsed.operation.walk(visit)
    return tuple(specs)


# ---------------------------------------------------------------------------
# Reversible Complex-to-Real-Pair (Re, Im) Boundary Adapter
# ---------------------------------------------------------------------------


def _complex_component_dtype_name(dtype_name: str, /) -> tuple[bool, str]:
    if dtype_name in _COMPLEX_TO_REAL_DTYPE:
        return True, _COMPLEX_TO_REAL_DTYPE[dtype_name]
    return False, dtype_name


def _require_finite_host_array(array: np.ndarray, label: str, /) -> None:
    if (
        np.issubdtype(array.dtype, np.inexact) or array.dtype.name == "bfloat16"
    ) and not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain finite values.")


def _rejoin_real_imag(
    real: np.ndarray, imag: np.ndarray, logical_dtype_name: str, /
) -> np.ndarray:
    """Bit-exact real/imag recombination without float32 -> complex128 promotion."""
    target = np.dtype(logical_dtype_name)
    out = np.empty(real.shape, dtype=target)
    out.real = real
    out.imag = imag
    return out


@final
class ComplexBoundarySlot(StrictModule, NonTrainableState):
    """Mapping of one logical tensor slot to 1 real or 2 ``(Re, Im)`` lowered slots."""

    logical_index: int = eqx.field(static=True)
    logical_name: str = eqx.field(static=True)
    is_complex: bool = eqx.field(static=True)
    logical_dtype: str = eqx.field(static=True)
    component_dtype: str = eqx.field(static=True)
    shape: tuple[int, ...] = eqx.field(static=True)
    lowered_indices: tuple[int, ...] = eqx.field(static=True)
    lowered_names: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        logical_index: int,
        logical_name: str,
        is_complex: bool,
        logical_dtype: str,
        component_dtype: str,
        shape: Sequence[int],
        lowered_indices: Sequence[int],
        lowered_names: Sequence[str],
    ) -> None:
        if isinstance(logical_index, bool) or not isinstance(logical_index, int):
            raise TypeError("logical_index must be an integer.")
        if logical_index < 0:
            raise ValueError("logical_index must be non-negative.")
        if not isinstance(logical_name, str) or not logical_name.strip():
            raise ValueError("logical_name must be a non-empty string.")
        if not isinstance(is_complex, bool):
            raise TypeError("is_complex must be a bool.")
        logical_dt = canonical_dtype_name(logical_dtype)
        comp_dt = canonical_dtype_name(component_dtype)
        expected_complex, expected_comp = _complex_component_dtype_name(logical_dt)
        if expected_complex != is_complex or expected_comp != comp_dt:
            raise ValueError(
                f"ComplexBoundarySlot {logical_name!r} dtype mismatch: "
                f"logical={logical_dt}, is_complex={is_complex}, component={comp_dt}."
            )
        canonical_shape = _canonical_shape(shape, f"slot {logical_name!r} shape")
        idx_tuple = tuple(lowered_indices)
        name_tuple = tuple(str(name) for name in lowered_names)
        expected_arity = 2 if is_complex else 1
        if len(idx_tuple) != expected_arity or len(name_tuple) != expected_arity:
            raise ValueError(
                f"ComplexBoundarySlot {logical_name!r} expects {expected_arity} lowered "
                "indices and names."
            )
        if any(
            isinstance(idx, bool) or not isinstance(idx, int) or idx < 0
            for idx in idx_tuple
        ):
            raise ValueError("lowered_indices must be non-negative integers.")
        if any(not name for name in name_tuple):
            raise ValueError("lowered_names must be non-empty strings.")
        self.logical_index = logical_index
        self.logical_name = logical_name.strip()
        self.is_complex = is_complex
        self.logical_dtype = logical_dt
        self.component_dtype = comp_dt
        self.shape = canonical_shape
        self.lowered_indices = idx_tuple
        self.lowered_names = name_tuple

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_index": self.logical_index,
            "logical_name": self.logical_name,
            "is_complex": self.is_complex,
            "logical_dtype": self.logical_dtype,
            "component_dtype": self.component_dtype,
            "shape": list(self.shape),
            "lowered_indices": list(self.lowered_indices),
            "lowered_names": list(self.lowered_names),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> ComplexBoundarySlot:
        expected = {
            "logical_index",
            "logical_name",
            "is_complex",
            "logical_dtype",
            "component_dtype",
            "shape",
            "lowered_indices",
            "lowered_names",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "ComplexBoundarySlot fields are not canonical; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        return cls(
            logical_index=value["logical_index"],
            logical_name=str(value["logical_name"]),
            is_complex=value["is_complex"],
            logical_dtype=str(value["logical_dtype"]),
            component_dtype=str(value["component_dtype"]),
            shape=tuple(value["shape"]),
            lowered_indices=tuple(value["lowered_indices"]),
            lowered_names=tuple(str(item) for item in value["lowered_names"]),
        )


@final
class ComplexBoundaryMetadata(StrictModule, NonTrainableState):
    """Canonical reversible boundary metadata for complex-to-real-pair lowering."""

    mode: ComplexBoundaryMode = eqx.field(static=True)
    input_slots: tuple[ComplexBoundarySlot, ...] = eqx.field(static=True)
    output_slots: tuple[ComplexBoundarySlot, ...] = eqx.field(static=True)
    has_complex_inputs: bool = eqx.field(static=True)
    has_complex_outputs: bool = eqx.field(static=True)
    single_output: bool = eqx.field(static=True)
    metadata_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: ComplexBoundaryMode,
        input_slots: Sequence[ComplexBoundarySlot],
        output_slots: Sequence[ComplexBoundarySlot],
        single_output: bool,
    ) -> None:
        parsed_mode = parse(mode, ComplexBoundaryMode, "mode")
        if not isinstance(single_output, bool):
            raise TypeError("single_output must be a bool.")
        in_slots = tuple(input_slots)
        out_slots = tuple(output_slots)
        if not in_slots or any(
            not isinstance(slot, ComplexBoundarySlot) for slot in in_slots
        ):
            raise TypeError(
                "input_slots must be a non-empty sequence of ComplexBoundarySlot."
            )
        if not out_slots or any(
            not isinstance(slot, ComplexBoundarySlot) for slot in out_slots
        ):
            raise TypeError(
                "output_slots must be a non-empty sequence of ComplexBoundarySlot."
            )
        if single_output and len(out_slots) != 1:
            raise ValueError("single_output=True requires exactly one output slot.")
        for slots in (in_slots, out_slots):
            if tuple(slot.logical_index for slot in slots) != tuple(range(len(slots))):
                raise ValueError(
                    "Complex boundary logical slot indices must be consecutive."
                )
            indices = tuple(index for slot in slots for index in slot.lowered_indices)
            if indices != tuple(range(len(indices))):
                raise ValueError(
                    "Complex boundary lowered slot indices must be consecutive."
                )
            names = tuple(name for slot in slots for name in slot.lowered_names)
            if len(set(names)) != len(names):
                raise ValueError("Complex boundary lowered slot names must be unique.")
        has_complex_in = any(slot.is_complex for slot in in_slots)
        has_complex_out = any(slot.is_complex for slot in out_slots)
        if parsed_mode == "refuse" and (has_complex_in or has_complex_out):
            raise ValueError(
                "ComplexBoundaryMetadata with mode='refuse' cannot contain complex slots."
            )
        self.mode = parsed_mode
        self.input_slots = in_slots
        self.output_slots = out_slots
        self.has_complex_inputs = has_complex_in
        self.has_complex_outputs = has_complex_out
        self.single_output = single_output
        self.metadata_id = canonical_fingerprint(
            {
                "kind": "export-complex-boundary-metadata",
                "mode": parsed_mode,
                "input_slots": [slot.to_dict() for slot in in_slots],
                "output_slots": [slot.to_dict() for slot in out_slots],
                "single_output": single_output,
            }
        )

    @property
    def lowered_input_count(self) -> int:
        return sum(len(slot.lowered_indices) for slot in self.input_slots)

    @property
    def lowered_output_count(self) -> int:
        return sum(len(slot.lowered_indices) for slot in self.output_slots)

    def split_inputs(self, logical_inputs: Sequence[Any], /) -> tuple[np.ndarray, ...]:
        """Validate logical host inputs and split complex arrays into ``(Re, Im)`` pairs."""
        if len(logical_inputs) != len(self.input_slots):
            raise ValueError(
                f"Expected {len(self.input_slots)} logical inputs; got {len(logical_inputs)}."
            )
        lowered: list[np.ndarray] = []
        for slot, raw in zip(self.input_slots, logical_inputs, strict=True):
            array = np.asarray(raw)
            if tuple(array.shape) != slot.shape:
                raise ValueError(
                    f"Input {slot.logical_index} ({slot.logical_name!r}) expected shape "
                    f"{slot.shape}; got {array.shape}."
                )
            if canonical_dtype_name(array.dtype) != slot.logical_dtype:
                raise TypeError(
                    f"Input {slot.logical_index} ({slot.logical_name!r}) expected dtype "
                    f"{slot.logical_dtype}; got {canonical_dtype_name(array.dtype)}."
                )
            _require_finite_host_array(
                array, f"Input {slot.logical_index} ({slot.logical_name!r})"
            )
            if slot.is_complex:
                component = jnp.dtype(slot.component_dtype)
                lowered.append(np.require(array.real, dtype=component, requirements="C"))
                lowered.append(np.require(array.imag, dtype=component, requirements="C"))
            else:
                lowered.append(
                    np.require(
                        array, dtype=jnp.dtype(slot.logical_dtype), requirements="C"
                    )
                )
        return tuple(lowered)

    def rejoin_outputs(
        self, lowered_outputs: Sequence[Any], /
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Validate lowered host outputs and rejoin ``(Re, Im)`` pairs bit-exactly."""
        expected_count = self.lowered_output_count
        if len(lowered_outputs) != expected_count:
            raise ValueError(
                f"Expected {expected_count} lowered outputs; got {len(lowered_outputs)}."
            )
        rejoined: list[np.ndarray] = []
        for slot in self.output_slots:
            if slot.is_complex:
                re_idx, im_idx = slot.lowered_indices
                real = np.asarray(lowered_outputs[re_idx])
                imag = np.asarray(lowered_outputs[im_idx])
                for part_name, part in (("real", real), ("imag", imag)):
                    if tuple(part.shape) != slot.shape:
                        raise ValueError(
                            f"Output {slot.logical_index} ({slot.logical_name!r} {part_name}) "
                            f"expected shape {slot.shape}; got {part.shape}."
                        )
                    if canonical_dtype_name(part.dtype) != slot.component_dtype:
                        raise TypeError(
                            f"Output {slot.logical_index} ({slot.logical_name!r} {part_name}) "
                            f"expected dtype {slot.component_dtype}; got "
                            f"{canonical_dtype_name(part.dtype)}."
                        )
                    _require_finite_host_array(
                        part,
                        f"Output {slot.logical_index} ({slot.logical_name!r} {part_name})",
                    )
                rejoined.append(_rejoin_real_imag(real, imag, slot.logical_dtype))
            else:
                (idx,) = slot.lowered_indices
                array = np.asarray(lowered_outputs[idx])
                if tuple(array.shape) != slot.shape:
                    raise ValueError(
                        f"Output {slot.logical_index} ({slot.logical_name!r}) expected "
                        f"shape {slot.shape}; got {array.shape}."
                    )
                if canonical_dtype_name(array.dtype) != slot.logical_dtype:
                    raise TypeError(
                        f"Output {slot.logical_index} ({slot.logical_name!r}) expected "
                        f"dtype {slot.logical_dtype}; got {canonical_dtype_name(array.dtype)}."
                    )
                _require_finite_host_array(
                    array, f"Output {slot.logical_index} ({slot.logical_name!r})"
                )
                rejoined.append(array)
        return rejoined[0] if self.single_output else tuple(rejoined)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "input_slots": [slot.to_dict() for slot in self.input_slots],
            "output_slots": [slot.to_dict() for slot in self.output_slots],
            "single_output": self.single_output,
            "metadata_id": self.metadata_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> ComplexBoundaryMetadata:
        expected = {
            "mode",
            "input_slots",
            "output_slots",
            "single_output",
            "metadata_id",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "ComplexBoundaryMetadata fields are not canonical; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        metadata = cls(
            mode=parse(value["mode"], ComplexBoundaryMode, "mode"),
            input_slots=tuple(
                ComplexBoundarySlot.from_dict(item) for item in value["input_slots"]
            ),
            output_slots=tuple(
                ComplexBoundarySlot.from_dict(item) for item in value["output_slots"]
            ),
            single_output=value["single_output"],
        )
        if str(value["metadata_id"]) != metadata.metadata_id:
            raise ValueError("ComplexBoundaryMetadata metadata_id checksum mismatch.")
        return metadata


@final
class ComplexBoundaryAdapter(StrictModule, NonTrainableState):
    """Adapted callable, lowered real-valued inputs, and reversible slot metadata."""

    wrapped_fn: Callable[..., Any]
    lowered_inputs: tuple[Any, ...]
    metadata: ComplexBoundaryMetadata


def _build_boundary_slots(
    specs: Sequence[tuple[str, tuple[int, ...], str]],
    /,
) -> tuple[ComplexBoundarySlot, ...]:
    slots: list[ComplexBoundarySlot] = []
    lowered_cursor = 0
    for logical_index, (name, shape, dtype_name) in enumerate(specs):
        is_complex, comp_dtype = _complex_component_dtype_name(dtype_name)
        if is_complex:
            indices: tuple[int, ...] = (lowered_cursor, lowered_cursor + 1)
            lowered_names: tuple[str, ...] = (f"{name}__real", f"{name}__imag")
            lowered_cursor += 2
        else:
            indices = (lowered_cursor,)
            lowered_names = (name,)
            lowered_cursor += 1
        slots.append(
            ComplexBoundarySlot(
                logical_index=logical_index,
                logical_name=name,
                is_complex=is_complex,
                logical_dtype=dtype_name,
                component_dtype=comp_dtype,
                shape=shape,
                lowered_indices=indices,
                lowered_names=lowered_names,
            )
        )
    return tuple(slots)


def _split_export_value(value: Any, slot: ComplexBoundarySlot, /) -> tuple[Any, ...]:
    if not slot.is_complex:
        return (value,)
    comp_dtype = jnp.dtype(slot.component_dtype)
    if isinstance(value, jax.ShapeDtypeStruct):
        part = jax.ShapeDtypeStruct(slot.shape, comp_dtype)
        return (part, part)
    array = jnp.asarray(value)
    if not isinstance(array, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(array))):
        raise ValueError(
            f"Complex input {slot.logical_index} ({slot.logical_name!r}) must be finite."
        )
    return (jnp.real(array).astype(comp_dtype), jnp.imag(array).astype(comp_dtype))


def _evaluate_output_specs(
    fn: Callable[..., Any],
    inputs: tuple[Any, ...],
    /,
) -> tuple[bool, tuple[jax.ShapeDtypeStruct, ...]]:
    out_struct = jax.eval_shape(fn, *inputs)
    out_leaves, out_tree = jax.tree.flatten(out_struct)
    output_count = len(out_leaves)
    single_tree = jax.tree.structure(0)
    tuple_tree = jax.tree.structure((0,) * output_count)
    if output_count == 0 or out_tree not in (single_tree, tuple_tree):
        raise TypeError(
            "Exported function must return one array output or a non-empty tuple of arrays."
        )
    return out_tree == single_tree, tuple(out_leaves)


def _make_split_callable(
    fn: Callable[..., Any],
    input_slots: tuple[ComplexBoundarySlot, ...],
    output_slots: tuple[ComplexBoundarySlot, ...],
    single_output: bool,
    /,
) -> Callable[..., Any]:
    def wrapped(*lowered_args: Any) -> Any:
        reconstructed_inputs: list[Any] = []
        for slot in input_slots:
            if slot.is_complex:
                re_idx, im_idx = slot.lowered_indices
                reconstructed_inputs.append(
                    jax.lax.complex(lowered_args[re_idx], lowered_args[im_idx])
                )
            else:
                (idx,) = slot.lowered_indices
                reconstructed_inputs.append(lowered_args[idx])
        raw_out = fn(*reconstructed_inputs)
        logical_outs = (raw_out,) if single_output else tuple(raw_out)
        lowered_outs: list[Any] = []
        for slot, out_value in zip(output_slots, logical_outs, strict=True):
            if slot.is_complex:
                comp_dtype = jnp.dtype(slot.component_dtype)
                lowered_outs.append(jnp.real(out_value).astype(comp_dtype))
                lowered_outs.append(jnp.imag(out_value).astype(comp_dtype))
            else:
                lowered_outs.append(out_value)
        return lowered_outs[0] if len(lowered_outs) == 1 else tuple(lowered_outs)

    return wrapped


def wrap_complex_boundary(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    mode: ComplexBoundaryMode = "split-real-imag",
    /,
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> ComplexBoundaryAdapter:
    """Wrap ``fn`` with reversible ``(Re, Im)`` boundary adaptation or complex refusal."""
    if not callable(fn):
        raise TypeError(f"fn must be callable; got {type(fn).__name__}.")
    parsed_mode = parse(mode, ComplexBoundaryMode, "mode")
    normalized_inputs = tuple(_normalize_export_input(value) for value in inputs)
    if not normalized_inputs:
        raise ValueError("wrap_complex_boundary requires at least one input.")
    in_names = _canonical_names(
        input_names, len(normalized_inputs), "input", "input_names"
    )
    single_output, out_structs = _evaluate_output_specs(fn, normalized_inputs)
    out_names = _canonical_names(output_names, len(out_structs), "output", "output_names")
    in_specs = tuple(
        (name, tuple(item.shape), canonical_dtype_name(item.dtype))
        for name, item in zip(in_names, normalized_inputs, strict=True)
    )
    out_specs = tuple(
        (name, tuple(item.shape), canonical_dtype_name(item.dtype))
        for name, item in zip(out_names, out_structs, strict=True)
    )
    in_slots = _build_boundary_slots(in_specs)
    out_slots = _build_boundary_slots(out_specs)
    complex_labels = [
        f"input:{slot.logical_name} ({slot.logical_dtype})"
        for slot in in_slots
        if slot.is_complex
    ] + [
        f"output:{slot.logical_name} ({slot.logical_dtype})"
        for slot in out_slots
        if slot.is_complex
    ]
    match parsed_mode:
        case "refuse":
            if complex_labels:
                raise ValueError(
                    "Complex tensors are refused under complex_boundary='refuse': "
                    + ", ".join(complex_labels)
                    + "."
                )
            metadata = ComplexBoundaryMetadata(
                mode="refuse",
                input_slots=in_slots,
                output_slots=out_slots,
                single_output=single_output,
            )
            return ComplexBoundaryAdapter(
                wrapped_fn=fn,
                lowered_inputs=normalized_inputs,
                metadata=metadata,
            )
        case "split-real-imag":
            metadata = ComplexBoundaryMetadata(
                mode="split-real-imag",
                input_slots=in_slots,
                output_slots=out_slots,
                single_output=single_output,
            )
            if not complex_labels:
                return ComplexBoundaryAdapter(
                    wrapped_fn=fn,
                    lowered_inputs=normalized_inputs,
                    metadata=metadata,
                )
            lowered: list[Any] = []
            for value, slot in zip(normalized_inputs, in_slots, strict=True):
                lowered.extend(_split_export_value(value, slot))
            wrapped = _make_split_callable(fn, in_slots, out_slots, single_output)
            return ComplexBoundaryAdapter(
                wrapped_fn=wrapped,
                lowered_inputs=tuple(lowered),
                metadata=metadata,
            )
        case _:
            assert_never(parsed_mode)


# ---------------------------------------------------------------------------
# AST-level stablehlo.custom_call -> tensorrt.opaque_plugin Rewriter
# ---------------------------------------------------------------------------


def _python_to_mlir_attr(value: Any, /) -> ir.Attribute:
    """Convert canonical immutable Python metadata to a typed MLIR attribute."""
    if isinstance(value, bool):
        return ir.BoolAttr.get(value)
    if isinstance(value, int):
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("MLIR plugin creator_params floats must be finite.")
        return ir.FloatAttr.get_f64(value)
    if isinstance(value, str):
        return ir.StringAttr.get(value)
    if isinstance(value, Mapping):
        return ir.DictAttr.get(
            {str(key): _python_to_mlir_attr(item) for key, item in sorted(value.items())}
        )
    if isinstance(value, (tuple, list)):
        if value and all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
            for item in value
        ):
            return ir.DictAttr.get(
                {key: _python_to_mlir_attr(item) for key, item in sorted(value)}
            )
        return ir.ArrayAttr.get([_python_to_mlir_attr(item) for item in value])
    raise TypeError(
        f"Unsupported plugin creator_params value type {type(value).__name__!r}."
    )


def _index_plugin_bindings(
    bindings: Sequence[OpaquePluginBinding],
    /,
) -> dict[str, tuple[OpaquePluginBinding, ...]]:
    grouped: dict[str, list[OpaquePluginBinding]] = {}
    seen_pairs: set[tuple[str, str | None]] = set()
    for binding in bindings:
        target = str(binding.custom_call_target)
        key = binding.backend_config_key
        if not target:
            raise ValueError("Plugin binding custom_call_target must be non-empty.")
        pair = (target, key)
        if pair in seen_pairs:
            raise ValueError(
                f"Duplicate plugin binding for custom_call_target={target!r}, "
                f"backend_config_key={key!r}."
            )
        seen_pairs.add(pair)
        grouped.setdefault(target, []).append(binding)
    for target, entries in grouped.items():
        has_unkeyed = any(entry.backend_config_key is None for entry in entries)
        has_keyed = any(entry.backend_config_key is not None for entry in entries)
        if has_unkeyed and has_keyed:
            raise ValueError(
                f"Ambiguous plugin bindings for target {target!r}: cannot mix "
                "unkeyed (backend_config_key=None) and keyed bindings."
            )
    return {target: tuple(entries) for target, entries in grouped.items()}


def _extract_custom_call_backend_config(
    operation: ir.Operation,
    /,
) -> tuple[dict[str, ir.Attribute], frozenset[str], str | None]:
    """Read MLIR backend_config attributes without textual regex inspection."""
    dict_attrs: dict[str, ir.Attribute] = {}
    keys: set[str] = set()
    raw_string: str | None = None
    for attr_name in ("backend_config", "mhlo.backend_config"):
        if attr_name not in operation.attributes:
            continue
        attr = operation.attributes[attr_name]
        try:
            dict_attr = ir.DictAttr(attr)
        except ValueError:
            try:
                str_attr = ir.StringAttr(attr)
            except ValueError:
                continue
            text = str_attr.value
            if text:
                raw_string = text
                keys.add(text)
                try:
                    decoded = json.loads(text)
                except json.JSONDecodeError:
                    decoded = None
                if isinstance(decoded, Mapping):
                    keys.update(str(k) for k in decoded)
            continue
        for named in dict_attr:
            dict_attrs[named.name] = named.attr
            keys.add(named.name)
            try:
                value_text = ir.StringAttr(named.attr).value
            except ValueError:
                continue
            if value_text:
                keys.add(f"{named.name}={value_text}")
    return dict_attrs, frozenset(keys), raw_string


def _resolve_custom_call_binding(
    target: str,
    config_keys: frozenset[str],
    raw_string: str | None,
    by_target: Mapping[str, tuple[OpaquePluginBinding, ...]],
    /,
) -> OpaquePluginBinding:
    candidates = by_target.get(target)
    if not candidates:
        raise ValueError(
            f"No TensorRT plugin binding registered for stablehlo.custom_call "
            f"target {target!r}."
        )
    if len(candidates) == 1 and candidates[0].backend_config_key is None:
        return candidates[0]
    matched = [
        binding
        for binding in candidates
        if binding.backend_config_key is not None
        and (
            binding.backend_config_key in config_keys
            or binding.backend_config_key == raw_string
        )
    ]
    if not matched:
        expected_keys = sorted(
            binding.backend_config_key
            for binding in candidates
            if binding.backend_config_key is not None
        )
        raise ValueError(
            f"No TensorRT plugin binding matched stablehlo.custom_call target "
            f"{target!r}; observed backend_config keys={sorted(config_keys)}, "
            f"registered backend_config_key options={expected_keys}."
        )
    if len(matched) > 1:
        matched_keys = sorted(
            binding.backend_config_key
            for binding in matched
            if binding.backend_config_key is not None
        )
        raise ValueError(
            f"Ambiguous TensorRT plugin bindings matched stablehlo.custom_call "
            f"target {target!r}: matched backend_config_key values {matched_keys}."
        )
    return matched[0]


def _replace_custom_call_with_plugin(
    operation: ir.Operation,
    binding: OpaquePluginBinding,
    inherited_attrs: Mapping[str, ir.Attribute],
    /,
) -> None:
    merged_params: dict[str, ir.Attribute] = dict(inherited_attrs)
    for key, value in binding.creator_params:
        merged_params[str(key)] = _python_to_mlir_attr(value)
    ordered_params = {key: merged_params[key] for key in sorted(merged_params)}
    with ir.InsertionPoint(operation):
        plugin_op = ir.Operation.create(
            "tensorrt.opaque_plugin",
            results=[result.type for result in operation.results],
            operands=list(operation.operands),
            regions=1,
            attributes={
                "dso_path": ir.StringAttr.get(binding.dso_path),
                "plugin_name": ir.StringAttr.get(binding.plugin_name),
                "plugin_version": ir.StringAttr.get(binding.plugin_version),
                "plugin_namespace": ir.StringAttr.get(binding.plugin_namespace),
                "creator_func": ir.StringAttr.get(binding.creator_func),
                "creator_params": ir.DictAttr.get(ordered_params),
            },
        )
        for old_result, new_result in zip(
            operation.results, plugin_op.results, strict=True
        ):
            old_result.replace_all_uses_with(new_result)
    operation.erase()


def rewrite_custom_calls_to_opaque_plugins(
    mlir_text: str,
    bindings: Sequence[OpaquePluginBinding],
    /,
) -> str:
    """Rewrite every ``stablehlo.custom_call`` op to ``tensorrt.opaque_plugin`` via MLIR AST.

    Traverses all nested regions and blocks using ``jax.extend.mlir.ir``,
    validates every ``stablehlo.custom_call`` against ``bindings`` (supporting
    ``backend_config_key`` disambiguation), fails closed on any unregistered or
    ambiguous custom call, and verifies IR integrity before returning.
    """
    if not isinstance(mlir_text, str) or not mlir_text.strip():
        raise ValueError("mlir_text must be a non-empty MLIR module string.")
    by_target = _index_plugin_bindings(bindings)
    with stablehlo_ir_context(allow_unregistered_dialects=True), ir.Location.unknown():
        parsed = ir.Module.parse(mlir_text)
        custom_calls: list[ir.Operation] = []

        def collect(operation: ir.Operation) -> ir.WalkResult:
            if operation.name == "stablehlo.custom_call":
                custom_calls.append(operation)
            return ir.WalkResult.ADVANCE

        parsed.operation.walk(collect)
        for operation in custom_calls:
            if "call_target_name" not in operation.attributes:
                raise ValueError(
                    "stablehlo.custom_call operation lacks call_target_name attribute."
                )
            target = ir.StringAttr(operation.attributes["call_target_name"]).value
            attrs = operation.attributes
            if (
                (
                    "has_side_effect" in attrs
                    and ir.BoolAttr(attrs["has_side_effect"]).value
                )
                or (
                    "output_operand_aliases" in attrs
                    and len(ir.ArrayAttr(attrs["output_operand_aliases"]))
                )
                or (
                    "called_computations" in attrs
                    and len(ir.ArrayAttr(attrs["called_computations"]))
                )
            ):
                raise ValueError(
                    f"TensorRT plugin rewrite refuses custom call {target!r} with "
                    "side effects, output aliases, or called computations."
                )
            dict_attrs, config_keys, raw_string = _extract_custom_call_backend_config(
                operation
            )
            binding = _resolve_custom_call_binding(
                target, config_keys, raw_string, by_target
            )
            _replace_custom_call_with_plugin(operation, binding, dict_attrs)
        if not parsed.operation.verify():
            raise ValueError(
                "Rewritten StableHLO/TensorRT plugin module failed MLIR verification."
            )
        remaining: list[str] = []

        def check_remaining(operation: ir.Operation) -> ir.WalkResult:
            if operation.name == "stablehlo.custom_call":
                remaining.append(operation.name)
            return ir.WalkResult.ADVANCE

        parsed.operation.walk(check_remaining)
        if remaining:
            raise RuntimeError(
                "Internal invariant failed: unrewritten stablehlo.custom_call ops remain."
            )
        return str(parsed)


def canonical_json_bytes(payload: Mapping[str, Any], /) -> bytes:
    """Serialize a canonical manifest payload to deterministic UTF-8 JSON bytes."""
    return (
        json.dumps(
            dict(payload),
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


__all__ = [
    "ComplexBoundaryAdapter",
    "ComplexBoundaryMetadata",
    "ComplexBoundaryMode",
    "ComplexBoundarySlot",
    "ExportSpecRole",
    "ExportTensorSpec",
    "OpaquePluginBinding",
    "PrecisionEvidenceEnvelope",
    "admit_export_dtypes",
    "canonical_dtype_name",
    "canonical_json_bytes",
    "collect_mlir_tensor_specs",
    "export_stablehlo_module",
    "legalize_stablehlo_scatters_and_gathers",
    "rewrite_custom_calls_to_opaque_plugins",
    "stablehlo_ir_context",
    "wrap_complex_boundary",
]
