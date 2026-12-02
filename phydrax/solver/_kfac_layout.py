#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from phydrax._trainable import partition_parameters
from phydrax.domain import ConcatenatedModelEvaluator, DomainFunction
from phydrax.typing import PyTree

from .._model import KFACAffineBlock, KFACLayoutProvider
from ..optim._kfac._blocks import initialize_block_state
from ..optim._kfac._config import KFAC
from ..optim._kfac._types import (
    AffineBlockSpec,
    KFACMetrics,
    KFACState,
    ParameterLayout,
    UncoveredBlockSpec,
)
from ._functional_run import require_empty_model_state


@dataclass(frozen=True, slots=True)
class KFACPlan:
    """Solver-owned execution plan for one KFAC parameter layout."""

    config: KFAC
    layout: ParameterLayout
    num_terms: int
    dtype: np.dtype

    def initialize(self, parameters: PyTree[Any], /) -> KFACState:
        flat, _ = ravel_pytree(parameters)
        if flat.size != self.layout.parameter_count:
            raise ValueError("KFAC parameter structure changed after plan construction.")
        count = jnp.asarray(0, dtype=jnp.int32)
        real = jnp.zeros((), dtype=self.dtype)
        return KFACState(
            step=count,
            curvature=initialize_block_state(
                self.layout,
                num_terms=self.num_terms,
                dtype=self.dtype,
            ),
            factor_updates=count,
            metrics=KFACMetrics(
                cg_iterations_max=count,
                cg_relative_residual_max=real,
                quadratic_update_norm=real,
                accepted_step_size=real,
                line_search_steps=count,
                candidate_value=real,
            ),
        )


def build_kfac_plan(
    config: KFAC,
    functions: Mapping[str, DomainFunction],
    parameters: PyTree[Any],
    /,
    *,
    num_terms: int,
) -> KFACPlan:
    """Build a static KFAC plan from solver-owned model semantics."""

    if int(num_terms) <= 0:
        raise ValueError("KFAC requires at least one ResidualPenalty term.")
    flat, _ = ravel_pytree(parameters)
    layout = discover_parameter_layout(
        functions,
        parameters,
        exact_block_max_size=config.exact_block_max_size,
        uncovered=config.uncovered,
    )
    return KFACPlan(
        config=config,
        layout=layout,
        num_terms=int(num_terms),
        dtype=flat.dtype,
    )


def _validate_affine_block(block: KFACAffineBlock, /, *, name: str) -> None:
    if block.parameterization != "direct" and not callable(block.coordinate_pullback):
        raise ValueError(
            f"KFAC transformed block {name} requires an exact coordinate_pullback."
        )
    complex_block = jnp.iscomplexobj(block.weight) or (
        block.bias is not None and jnp.iscomplexobj(block.bias)
    )
    if complex_block and block.coordinate_mode != "complex-cartesian":
        raise ValueError(
            f"KFAC complex block {name} requires coordinate_mode='complex-cartesian'."
        )
    if not complex_block and block.coordinate_mode != "real":
        raise ValueError(f"KFAC real block {name} must use coordinate_mode='real'.")
    if block.sharing_group is not None and not block.sharing_group:
        raise ValueError("KFAC sharing_group must be nonempty when supplied.")
    axes = (*block.output_axes, *block.input_axes)
    if axes and (
        len(set(axes)) != len(axes)
        or any(axis < 0 or axis >= jnp.asarray(block.weight).ndim for axis in axes)
    ):
        raise ValueError(f"KFAC block {name} declares invalid logical axes.")


def validate_model_coverage(
    functions: Mapping[str, DomainFunction],
    /,
) -> tuple[tuple[str, tuple[KFACAffineBlock, ...]], ...]:
    """Validate and return explicitly declared affine blocks covered by KFAC.

    KFAC curvature covers PARAMETER leaves only; a field with MODEL_STATE leaves
    raises `ValueError`.
    """

    layouts: list[tuple[str, tuple[KFACAffineBlock, ...]]] = []
    seen_parameter_ids: set[int] = set()
    for field_name, function in functions.items():
        evaluator = function.func
        require_empty_model_state(function, context=f"KFAC field {field_name!r}")
        trainable_function, _, _ = partition_parameters(function)
        trainable_leaves = tuple(jax.tree_util.tree_leaves(trainable_function))
        if not isinstance(evaluator, ConcatenatedModelEvaluator):
            if trainable_leaves and any(
                jnp.asarray(leaf).ndim != 0 for leaf in trainable_leaves
            ):
                raise ValueError(
                    f"KFAC field {field_name!r} has unsupported non-scalar "
                    "trainable state outside a KFAC layout provider."
                )
            continue
        binding = evaluator.binding
        model = evaluator.raw_model
        if not isinstance(model, KFACLayoutProvider):
            if trainable_leaves:
                raise ValueError(
                    f"KFAC field {field_name!r} uses unsupported model type "
                    f"{type(model).__name__}; expected a KFACLayoutProvider."
                )
            continue
        validation_errors = model.kfac_validation_errors()
        if validation_errors:
            raise ValueError(
                f"KFAC rejects {validation_errors[0]} in field {field_name!r}."
            )
        affine_blocks = model.kfac_affine_blocks()
        if not affine_blocks:
            raise ValueError(
                f"KFAC field {field_name!r} declared no affine parameter blocks."
            )
        if (binding.input_mode != "flat" or binding.batch_mode != "pointwise") and any(
            not block.output_axes for block in affine_blocks
        ):
            raise ValueError(
                "Structured/axis KFAC bindings require declared logical block axes."
            )
        named_blocks = tuple(
            (f"{field_name}/{block.name}", block) for block in affine_blocks
        )
        for block_name, block in named_blocks:
            _validate_affine_block(block, name=block_name)
            parameter_arrays = (block.weight,) + (
                () if block.bias is None else (block.bias,)
            )
            for parameter in parameter_arrays:
                parameter_id = id(parameter)
                if parameter_id in seen_parameter_ids and block.sharing_group is None:
                    raise ValueError(
                        "Shared KFAC parameters require one explicit sharing_group; "
                        f"duplicate ownership detected at {block_name}."
                    )
                seen_parameter_ids.add(parameter_id)
        layouts.append((field_name, affine_blocks))
    if not layouts:
        raise ValueError("KFAC found no trainable KFACLayoutProvider fields.")
    return tuple(layouts)


def _flat_leaf_slices(
    params: PyTree[Any], /
) -> tuple[dict[int, tuple[int, ...]], frozenset[int], int]:
    leaves = jax.tree_util.tree_leaves(params)
    offset = 0
    slices: dict[int, tuple[int, ...]] = {}
    complex_indices: set[int] = set()
    for leaf in leaves:
        array = jnp.asarray(leaf)
        size = array.size
        slices[id(leaf)] = tuple(range(offset, offset + size))
        if jnp.iscomplexobj(array):
            complex_indices.update(slices[id(leaf)])
        offset += size
    return slices, frozenset(complex_indices), offset


def discover_parameter_layout(
    functions: Mapping[str, DomainFunction],
    params: PyTree[Any],
    /,
    *,
    exact_block_max_size: int,
    uncovered: Literal["error", "diagonal"],
) -> ParameterLayout:
    """Map every covered affine block and classify all remaining trainable leaves."""

    if int(exact_block_max_size) < 0:
        raise ValueError("exact_block_max_size must be nonnegative.")
    if uncovered not in ("error", "diagonal"):
        raise ValueError("uncovered must be either 'error' or 'diagonal'.")

    layouts = validate_model_coverage(functions)
    leaf_slices, complex_indices, parameter_count = _flat_leaf_slices(params)
    covered: set[int] = set()
    blocks: list[AffineBlockSpec] = []
    for field_name, affine_blocks in layouts:
        for block in affine_blocks:
            block_name = f"{field_name}/{block.name}"
            weight_indices = leaf_slices[id(block.weight)]
            bias_indices = () if block.bias is None else leaf_slices[id(block.bias)]
            weight_shape = tuple(block.weight.shape)
            output_axes = block.output_axes or (0,)
            input_axes = block.input_axes or tuple(
                axis for axis in range(len(weight_shape)) if axis not in output_axes
            )
            if set((*output_axes, *input_axes)) != set(range(len(weight_shape))):
                raise ValueError(
                    f"KFAC block {block_name} axes must partition its weight shape."
                )
            out_size = int(np.prod([weight_shape[axis] for axis in output_axes]))
            in_size = int(np.prod([weight_shape[axis] for axis in input_axes]))
            index_grid = np.asarray(weight_indices).reshape(weight_shape)
            ordered_indices = np.transpose(
                index_grid, (*output_axes, *input_axes)
            ).reshape((out_size, in_size))
            if block.bias is not None and len(bias_indices) != out_size:
                raise ValueError(
                    f"KFAC block {block_name} bias does not match logical outputs."
                )
            augmented_indices: list[int] = []
            for output_index in range(out_size):
                augmented_indices.extend(
                    int(value) for value in ordered_indices[output_index]
                )
                if block.bias is not None:
                    augmented_indices.append(bias_indices[output_index])
            block_indices = tuple(augmented_indices)
            overlap = covered.intersection(block_indices)
            if overlap:
                if block.sharing_group is not None and overlap == set(block_indices):
                    continue
                raise ValueError(
                    f"KFAC affine block {block_name} overlaps another parameter block."
                )
            covered.update(block_indices)
            blocks.append(
                AffineBlockSpec(
                    name=block_name,
                    indices=block_indices,
                    output_size=out_size,
                    input_size=in_size + int(block.bias is not None),
                    has_bias=block.bias is not None,
                    block_kind=block.block_kind,
                    input_axes=input_axes,
                    output_axes=output_axes,
                    coordinate_mode=block.coordinate_mode,
                    sharing_group=block.sharing_group,
                    reshape=block.reshape,
                    permutation=block.permutation,
                )
            )

    remaining = tuple(index for index in range(parameter_count) if index not in covered)
    uncovered_block: UncoveredBlockSpec | None = None
    if remaining:
        # Uncovered curvature is assembled in real coordinates (J^T J and its
        # diagonal); complex scalars need a declared complex-cartesian block.
        complex_remaining = complex_indices.intersection(remaining)
        if complex_remaining:
            raise ValueError(
                "KFAC uncovered curvature requires real trainable parameters; "
                f"{len(complex_remaining)} complex scalars lie outside declared "
                "complex-cartesian affine blocks."
            )
        if len(remaining) <= int(exact_block_max_size):
            approximation: Literal["exact", "diagonal"] = "exact"
        elif uncovered == "diagonal":
            approximation = "diagonal"
        else:
            raise ValueError(
                "KFAC found unsupported trainable parameters outside declared affine blocks "
                f"({len(remaining)} scalars); set uncovered='diagonal' or increase "
                "exact_block_max_size."
            )
        uncovered_block = UncoveredBlockSpec(
            name="uncovered",
            indices=remaining,
            approximation=approximation,
        )
    return ParameterLayout(tuple(blocks), uncovered_block, parameter_count)


__all__ = [
    "AffineBlockSpec",
    "KFACPlan",
    "ParameterLayout",
    "UncoveredBlockSpec",
    "build_kfac_plan",
    "discover_parameter_layout",
    "validate_model_coverage",
]
