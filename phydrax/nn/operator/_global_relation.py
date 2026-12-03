#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""FONet-style Global Relation boundary-trace completion for neural operators."""

from __future__ import annotations

import inspect
import math
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core

import phydrax.ein as ein
from phydrax._model._array import ModelInputSize

from ..._differentiation import (
    DerivativeContract,
    DerivativeRegularity,
    DerivativeRoute,
)
from ..._doc import DOC_KEY0
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._frozendict import frozendict
from ..._model._component import ModelExecutionContract
from ..._strict import StrictModule
from ..._trainable import ExplicitFreeze, fixed_field, NonTrainableState
from ..._validation import (
    canonical_identifier,
    real_number_array,
    unique_identifiers,
)
from ...enforcement._global_relation import (
    BatchExecutionMode,
    complete_global_relation_batch,
    GlobalRelationBatchSolution,
    GlobalRelationSolverConfig,
    PreparedGlobalRelation,
    VolumeQuadDim,
)
from ...geometry._affine_trace_lift import AbstractAffineTraceLift
from ...nonlinear._sensitivity import SensitivityStatus
from ...typing import (
    as_array,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    Identifiers,
    Int32,
    parse,
)
from .._contracts import (
    model_regularity,
    network_execution_contract,
    product_regularity,
    SMOOTH,
    sum_regularity,
)
from .._keys import EvalKey
from .adapters import SupportsPreparedOperatorContext
from .capabilities import ConfiguredOperatorContract
from .data import (
    FunctionSamples,
    OperatorBatch,
    OperatorFieldBatch,
    OperatorOutputSpec,
    OperatorPrediction,
)
from .engine import AbstractOperatorModel


# ---------------------------------------------------------------------------
# Nominal Dimensions & Closed Selectors
# ---------------------------------------------------------------------------


class _RequiredInputDim(Dim, minimum=0):
    """Number of required ``OperatorBatch.inputs`` keys for boundary extraction."""


class _SharedKeyDim(Dim, minimum=0):
    """Number of explicitly shared ``boundary_data`` keys never sliced across cases."""


class _GridSiteDim(Dim, minimum=1):
    """Number of flattened structured-grid sites in grid-mode completion."""


type CompletedOperatorQueryMode = Literal["point", "grid"]


# ---------------------------------------------------------------------------
# Boundary Data Extractor Protocol & Canonical Implementations
# ---------------------------------------------------------------------------


class AbstractBoundaryDataExtractor(StrictModule, NonTrainableState):
    """Extract batched Global Relation ``boundary_data`` from an ``OperatorBatch``."""

    __strict_abstract__ = True

    extractor_id: eqx.AbstractVar[str]
    required_inputs: eqx.AbstractVar[tuple[str, ...]]

    def shared_boundary_keys(self) -> tuple[str, ...]:
        """Return ``boundary_data`` keys whose leaves are shared across all cases."""
        return ()

    @abstractmethod
    def extract(self, batch: OperatorBatch, /) -> Mapping[str, Any]:
        """Return a ``boundary_data`` mapping aligned with ``batch.case_shape``."""


@final
class MappingBoundaryDataExtractor(AbstractBoundaryDataExtractor):
    """Map named ``OperatorBatch.inputs`` directly into ``boundary_data`` entries."""

    __strict_contract__ = True

    key_map: frozendict[str, str] = eqx.field(static=True)
    required_inputs: Identifiers[_RequiredInputDim] = eqx.field(static=True)
    extractor_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        key_map: Mapping[str, str],
        /,
        *,
        extractor_id: str | None = None,
    ) -> None:
        if not isinstance(key_map, Mapping):
            raise TypeError(
                "key_map must map boundary_data keys to OperatorBatch input names."
            )
        normalized: dict[str, str] = {}
        for raw_bd_key, raw_input_key in key_map.items():
            bd_key = canonical_identifier(raw_bd_key, "boundary_data key")
            input_key = canonical_identifier(raw_input_key, f"key_map[{bd_key!r}]")
            normalized[bd_key] = input_key
        sorted_items = sorted(normalized.items())
        ordered_map = frozendict(sorted_items)
        req_inputs = tuple(dict.fromkeys(input_key for _, input_key in sorted_items))
        parsed_req = parse(req_inputs, Identifiers[_RequiredInputDim], "required_inputs")
        resolved_id = (
            canonical_identifier(extractor_id, "extractor_id")
            if extractor_id is not None
            else canonical_fingerprint(
                {
                    "kind": "mapping-boundary-data-extractor",
                    "key_map": [[k, v] for k, v in sorted_items],
                }
            )
        )
        self.key_map = ordered_map
        self.required_inputs = parsed_req
        self.extractor_id = parse(resolved_id, Identifier, "extractor_id")

    @checked
    def extract(self, batch: OperatorBatch, /) -> Mapping[str, Any]:
        case_shape = batch.case_shape
        case_ndim = len(case_shape)
        extracted: dict[str, Array] = {}
        for bd_key, input_key in self.key_map.items():
            if input_key not in batch.inputs:
                raise KeyError(
                    f"MappingBoundaryDataExtractor missing required input {input_key!r}; "
                    f"available inputs: {tuple(batch.inputs)!r}."
                )
            samples = batch.function_input(input_key)
            if samples.values is None:
                raise ValueError(
                    f"OperatorBatch input {input_key!r} has no values for "
                    f"boundary_data key {bd_key!r}."
                )
            raw = jnp.asarray(samples.values)
            if not (
                jnp.issubdtype(raw.dtype, jnp.floating)
                or jnp.issubdtype(raw.dtype, jnp.integer)
            ):
                raise TypeError(
                    f"OperatorBatch input {input_key!r} must have a real numeric dtype; "
                    f"got {raw.dtype}."
                )
            arr = raw.astype(jnp.float64)
            if case_ndim > 0 and (
                arr.ndim < case_ndim or arr.shape[:case_ndim] != case_shape
            ):
                raise ValueError(
                    f"OperatorBatch input {input_key!r} has shape {arr.shape}, "
                    f"expected leading case_shape {case_shape}."
                )
            extracted[bd_key] = arr
        return frozendict(extracted)


@final
class CallableBoundaryDataExtractor(AbstractBoundaryDataExtractor):
    """Wrap a pure user callable extracting ``boundary_data`` from an ``OperatorBatch``."""

    __strict_contract__ = True

    fn: Callable[[OperatorBatch], Mapping[str, Any]]
    required_inputs: Identifiers[_RequiredInputDim] = eqx.field(static=True)
    shared_keys: Identifiers[_SharedKeyDim] = eqx.field(static=True)
    identity: Identifier = eqx.field(static=True)
    extractor_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        fn: Callable[[OperatorBatch], Mapping[str, Any]],
        /,
        *,
        required_inputs: Sequence[str] = (),
        shared_keys: Sequence[str] = (),
        identity: str,
    ) -> None:
        ident = canonical_identifier(identity, "identity")
        req = unique_identifiers(
            required_inputs, "required_inputs", allow_empty=True, sort=False
        )
        shared = unique_identifiers(
            shared_keys, "shared_keys", allow_empty=True, sort=False
        )
        parsed_req = parse(req, Identifiers[_RequiredInputDim], "required_inputs")
        parsed_shared = parse(shared, Identifiers[_SharedKeyDim], "shared_keys")
        resolved_id = canonical_fingerprint(
            {
                "kind": "callable-boundary-data-extractor",
                "identity": ident,
                "required_inputs": list(parsed_req),
                "shared_keys": list(parsed_shared),
            }
        )
        self.fn = fn
        self.required_inputs = parsed_req
        self.shared_keys = parsed_shared
        self.identity = parse(ident, Identifier, "identity")
        self.extractor_id = parse(resolved_id, Identifier, "extractor_id")

    def shared_boundary_keys(self) -> tuple[str, ...]:
        """Return ``boundary_data`` keys explicitly declared shared across cases."""
        return self.shared_keys

    @checked
    def extract(self, batch: OperatorBatch, /) -> Mapping[str, Any]:
        for input_key in self.required_inputs:
            if input_key not in batch.inputs:
                raise KeyError(
                    f"CallableBoundaryDataExtractor {self.identity!r} missing required "
                    f"input {input_key!r}; available inputs: {tuple(batch.inputs)!r}."
                )
        result = self.fn(batch)
        if not isinstance(result, Mapping):
            raise TypeError(
                f"CallableBoundaryDataExtractor {self.identity!r} must return a Mapping; "
                f"got {type(result).__name__}."
            )
        missing_shared = tuple(k for k in self.shared_keys if k not in result)
        if missing_shared:
            raise KeyError(
                f"CallableBoundaryDataExtractor {self.identity!r} declared shared_keys "
                f"{missing_shared!r} missing from extracted boundary_data {tuple(result)!r}."
            )
        for key, value in result.items():
            if isinstance(value, FunctionSamples):
                raise TypeError(
                    f"boundary_data[{key!r}] must be an array, scalar, or callable, "
                    "not FunctionSamples."
                )
        return frozendict(result)


# ---------------------------------------------------------------------------
# Internal Validation, Contraction & Context Helpers
# ---------------------------------------------------------------------------


def _positional_arity(fn: Callable[..., Any], /) -> int | None:
    """Return positional parameter count, or ``None`` for variadic ``*args``."""
    sig = inspect.signature(fn)
    count = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


def _resolve_nonlinear_binding(
    nonlinear_term: Any,
    case_conditioned_nonlinear: bool | None,
    /,
) -> tuple[Any, bool, int]:
    """Validate ``nonlinear_term`` and resolve its positional calling arity once."""
    if case_conditioned_nonlinear is not None and not isinstance(
        case_conditioned_nonlinear, bool
    ):
        raise TypeError("case_conditioned_nonlinear must be a bool or None.")
    if nonlinear_term is None:
        if case_conditioned_nonlinear is True:
            raise ValueError(
                "case_conditioned_nonlinear=True requires a callable nonlinear_term."
            )
        return None, False, 0
    if not callable(nonlinear_term):
        raise TypeError("nonlinear_term must be callable or None.")
    arity = _positional_arity(nonlinear_term)
    if arity == 0:
        raise ValueError(
            "nonlinear_term must accept at least one positional argument (u, ...)."
        )
    if case_conditioned_nonlinear is True:
        if arity is not None and arity < 3:
            raise ValueError(
                "case_conditioned_nonlinear=True requires nonlinear_term to accept "
                f"(u, coords, case_data); got positional arity {arity}."
            )
        return nonlinear_term, True, 3
    if case_conditioned_nonlinear is False:
        return nonlinear_term, False, 1 if arity == 1 else 2
    if arity is not None and arity >= 3:
        return nonlinear_term, True, 3
    if arity == 1:
        return nonlinear_term, False, 1
    return nonlinear_term, False, 2


def _resolve_target_field(
    base_operator: AbstractOperatorModel,
    target_field: str | None,
    /,
) -> tuple[str, OperatorOutputSpec]:
    """Validate and select the scalar output field completed by the Global Relation."""
    specs = base_operator.operator_output_specs
    if not specs:
        raise ValueError("base_operator must declare at least one output field.")
    if target_field is None:
        if len(specs) != 1:
            raise ValueError(
                "target_field is required when base_operator declares multiple outputs: "
                f"{tuple(specs)!r}."
            )
        resolved = next(iter(specs))
    else:
        resolved = canonical_identifier(target_field, "target_field")
        if resolved not in specs:
            raise KeyError(
                f"Unknown target_field {resolved!r}; base_operator declares {tuple(specs)!r}."
            )
    spec = specs[resolved]
    if spec.classification is not None:
        raise ValueError(
            f"BoundaryCompletedOperator cannot complete classification field {resolved!r}."
        )
    if spec.channels not in ("scalar", 1):
        raise ValueError(
            f"BoundaryCompletedOperator requires a scalar or single-channel output field; "
            f"target_field {resolved!r} has channels={spec.channels!r}."
        )
    return resolved, spec


def _validate_grid_indices(
    grid_quadrature_indices: ConvertibleToArray,
    n_volume: int,
    /,
) -> tuple[Array, int]:
    idx_np = np.asarray(grid_quadrature_indices)
    if idx_np.dtype.kind not in "iu":
        raise TypeError("grid_quadrature_indices must contain integer indices.")
    if idx_np.ndim != 1 or idx_np.shape[0] != n_volume:
        raise ValueError(
            f"grid_quadrature_indices must have shape ({n_volume},); got {idx_np.shape}."
        )
    if bool(np.any(idx_np < 0)):
        raise ValueError("grid_quadrature_indices must be nonnegative.")
    max_idx = int(np.max(idx_np))
    if max_idx > int(np.iinfo(np.int32).max):
        raise ValueError("grid_quadrature_indices exceeds int32 range.")
    idx_arr = as_array(
        idx_np.astype(np.int32), Int32[VolumeQuadDim], "grid_quadrature_indices"
    )
    return idx_arr, max_idx


def _validate_grid_weights(
    grid_to_volume_weights: ConvertibleToArray,
    n_volume: int,
    /,
) -> Array:
    w_host = real_number_array(grid_to_volume_weights, "grid_to_volume_weights")
    if not bool(np.all(np.isfinite(w_host))):
        raise ValueError("grid_to_volume_weights must contain only finite entries.")
    if w_host.ndim != 2 or w_host.shape[0] != n_volume or w_host.shape[1] < 1:
        raise ValueError(
            f"grid_to_volume_weights must have shape ({n_volume}, N_grid >= 1); "
            f"got {w_host.shape}."
        )
    return as_array(
        w_host, Float64[VolumeQuadDim, _GridSiteDim], "grid_to_volume_weights"
    )


def _validate_grid_mapping(
    query_mode: CompletedOperatorQueryMode,
    n_volume: int,
    grid_quadrature_indices: ConvertibleToArray | None,
    grid_to_volume_weights: ConvertibleToArray | None,
    /,
) -> tuple[Array | None, Array | None, int]:
    """Validate optional grid-to-volume index or linear-weight mappings on the host."""
    if query_mode != "grid":
        if grid_quadrature_indices is not None or grid_to_volume_weights is not None:
            raise ValueError(
                "grid_quadrature_indices and grid_to_volume_weights are only valid "
                "when query_mode='grid'."
            )
        return None, None, -1
    if grid_quadrature_indices is not None and grid_to_volume_weights is not None:
        raise ValueError(
            "Specify at most one of grid_quadrature_indices or grid_to_volume_weights."
        )
    if grid_quadrature_indices is not None:
        idx_arr, max_idx = _validate_grid_indices(grid_quadrature_indices, n_volume)
        return idx_arr, None, max_idx
    if grid_to_volume_weights is not None:
        return None, _validate_grid_weights(grid_to_volume_weights, n_volume), -1
    return None, None, -1


def _require_certified_z(
    solution: GlobalRelationBatchSolution,
    *,
    require_pd: bool,
) -> Array:
    """Enforce Global Relation completion certification before synthesizing fields.

    Under JAX tracing, uncertified cases are masked to ``NaN`` (never silently
    propagating unconverged, nonfinite, singular, or non-PD trace coordinates).
    On the host, any uncertified case raises ``RuntimeError`` directing callers
    to ``complete_batch(batch)`` for full per-case diagnostics.
    """
    evidence = solution.evidence
    pd_ok = (
        evidence.pd_certified
        if require_pd
        else jnp.ones_like(evidence.converged, dtype=jnp.bool_)
    )
    singular_code = jnp.asarray(int(SensitivityStatus.SINGULAR), dtype=jnp.int32)
    nonsingular = evidence.sensitivity_status_code != singular_code
    cert = evidence.converged & evidence.finite & pd_ok & nonsingular
    if isinstance(solution.all_certified, jax_core.Tracer) or isinstance(
        cert, jax_core.Tracer
    ):
        mask = jnp.broadcast_to(cert[..., None], solution.z.shape)
        return jnp.where(
            mask,
            solution.z,
            jnp.full_like(solution.z, jnp.asarray(jnp.nan, dtype=solution.z.dtype)),
        )
    if not bool(jnp.all(cert)):
        raise RuntimeError(
            "Global Relation boundary completion failed certification "
            f"(status={evidence.status!r}, "
            f"sensitivity_status={evidence.sensitivity_status!r}); "
            "inspect per-case diagnostics with complete_batch(batch)."
        )
    return solution.z


def _broadcast_shared_boundary_data(
    boundary_data: Mapping[str, Any],
    case_shape: tuple[int, ...],
    shared_keys: tuple[str, ...],
    /,
) -> Mapping[str, Any]:
    """Broadcast explicitly shared leaves across ``case_shape`` so solvers never slice them."""
    if not case_shape or not shared_keys:
        return boundary_data
    shared_set = frozenset(shared_keys)

    def _broadcast_leaf(leaf: Any) -> Any:
        if eqx.is_array(leaf):
            arr = jnp.asarray(leaf)
            return jnp.broadcast_to(arr, (*case_shape, *arr.shape))
        return leaf

    return frozendict(
        (
            key,
            jax.tree.map(_broadcast_leaf, value) if key in shared_set else value,
        )
        for key, value in boundary_data.items()
    )


def _resolve_solver_boundary_partition(
    boundary_data: Mapping[str, Any],
    case_shape: tuple[int, ...],
    shared_keys: tuple[str, ...],
    /,
) -> tuple[Mapping[str, Any], tuple[str, ...] | None]:
    """Select zero-copy ``batched_boundary_keys`` when feasible, else broadcast shared leaves."""
    if not case_shape or not shared_keys:
        return boundary_data, None
    lead_ndim = len(case_shape)
    shared_set = frozenset(shared_keys)
    batched_keys: list[str] = []
    for key, value in boundary_data.items():
        if key in shared_set:
            continue
        array_leaves = [leaf for leaf in jax.tree.leaves(value) if eqx.is_array(leaf)]
        if not array_leaves:
            continue
        per_case_flags = [
            leaf.ndim >= lead_ndim and leaf.shape[:lead_ndim] == case_shape
            for leaf in array_leaves
        ]
        if all(per_case_flags):
            if not isinstance(key, str):
                return (
                    _broadcast_shared_boundary_data(
                        boundary_data, case_shape, shared_keys
                    ),
                    None,
                )
            batched_keys.append(key)
        elif any(per_case_flags):
            return (
                _broadcast_shared_boundary_data(boundary_data, case_shape, shared_keys),
                None,
            )
    return boundary_data, tuple(batched_keys)


def _split_scalar_channel(
    values: Array,
    case_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    /,
) -> tuple[Array, bool]:
    """Validate and split optional trailing singleton channel from field values."""
    arr = jnp.asarray(values, dtype=jnp.float64)
    scalar_shape = (*case_shape, *sample_shape)
    if arr.shape == scalar_shape:
        return arr, False
    if arr.shape == (*scalar_shape, 1):
        return arr[..., 0], True
    raise ValueError(
        f"Expected base operator output shape {scalar_shape} or {(*scalar_shape, 1)}; "
        f"got {arr.shape}."
    )


def _partition_batched_data(
    boundary_data: Mapping[str, Any],
    case_shape: tuple[int, ...],
    num_cases: int,
    /,
    *,
    shared_keys: tuple[str, ...] = (),
) -> tuple[Any, Any]:
    """Split ``boundary_data`` into flattened per-case leaves and shared leaves."""
    lead_ndim = len(case_shape)
    shared_set = frozenset(shared_keys)

    def _is_per_case(leaf: Any) -> bool:
        return (
            eqx.is_array(leaf)
            and leaf.ndim >= lead_ndim
            and leaf.shape[:lead_ndim] == case_shape
        )

    def _flatten_case(leaf: Array) -> Array:
        return leaf.reshape((num_cases, *leaf.shape[lead_ndim:]))

    per_case_map: dict[str, Any] = {}
    shared_map: dict[str, Any] = {}
    for key, value in boundary_data.items():
        if key in shared_set:
            per_case_map[key] = None
            shared_map[key] = value
        else:
            pc_val, sh_val = eqx.partition(value, _is_per_case)
            per_case_map[key] = jax.tree.map(_flatten_case, pc_val)
            shared_map[key] = sh_val
    return frozendict(per_case_map), frozendict(shared_map)


def _synthesize_completed_values(
    lift: AbstractAffineTraceLift,
    coords: Array,
    z: Array,
    v_scalar: Array,
    boundary_data: Mapping[str, Any],
    case_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    per_case_coords: bool,
    /,
    *,
    shared_keys: tuple[str, ...] = (),
) -> Array:
    """Synthesize ``u = L_0(d)(x) + l(x) @ z* + beta(x) * v`` for shared or per-case coords."""
    if not per_case_coords or not case_shape:
        completed = lift.completed_value(coords, z, v_scalar, boundary_data)
        return jnp.broadcast_to(completed, (*case_shape, *sample_shape)).astype(
            jnp.float64
        )
    num_cases = math.prod(case_shape)
    coords_flat = coords.reshape((num_cases, *sample_shape, coords.shape[-1]))
    z_flat = z.reshape((num_cases, z.shape[-1]))
    v_flat = v_scalar.reshape((num_cases, *sample_shape))
    per_case_bd, shared_bd = _partition_batched_data(
        boundary_data,
        case_shape,
        num_cases,
        shared_keys=shared_keys,
    )

    def _eval_case(c_i: Array, z_i: Array, v_i: Array, bd_i: Any) -> Array:
        bd_full = eqx.combine(bd_i, shared_bd)
        return lift.completed_value(c_i, z_i, v_i, bd_full)

    stacked = jax.vmap(_eval_case)(coords_flat, z_flat, v_flat, per_case_bd)
    return stacked.reshape((*case_shape, *sample_shape)).astype(jnp.float64)


def _extract_grid_volume_values(
    v_grid_scalar: Array,
    case_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
    n_volume: int,
    indices: Array | None,
    weights: Array | None,
    max_grid_index: int,
    /,
) -> Array:
    """Map grid-mode base field values to the Global Relation volume quadrature sites."""
    n_grid = math.prod(sample_shape)
    v_flat = v_grid_scalar.reshape((*case_shape, n_grid))
    if weights is not None:
        if n_grid != weights.shape[1]:
            raise ValueError(
                f"Flattened grid size ({n_grid}) does not match "
                f"grid_to_volume_weights columns ({weights.shape[1]})."
            )
        return ein.contract("...g,vg->...v", v_flat, weights).astype(jnp.float64)
    if indices is not None:
        if max_grid_index >= n_grid:
            raise ValueError(
                f"grid_quadrature_indices max index ({max_grid_index}) is out of "
                f"bounds for flattened grid size {n_grid}."
            )
        return jnp.take(v_flat, indices, axis=-1).astype(jnp.float64)
    if n_grid != n_volume:
        raise ValueError(
            f"Grid mode without grid_quadrature_indices or grid_to_volume_weights "
            f"requires flattened grid size ({n_grid}) to match "
            f"prepared_relation.volume_coords count ({n_volume})."
        )
    return v_flat.astype(jnp.float64)


def _apply_query_mask(
    values: Array,
    query: FunctionSamples,
    case_shape: tuple[int, ...],
    has_channel: bool,
    /,
) -> Array:
    """Zero masked query sites when the query carries an explicit mask."""
    if query.mask is None:
        return values
    mask = query.mask_array(case_shape=case_shape)
    if has_channel:
        mask = mask[..., None]
    return jnp.where(mask, values, jnp.zeros_like(values))


def _boundary_completed_contract(
    model: BoundaryCompletedOperator,
    /,
) -> ConfiguredOperatorContract:
    """Construct the runtime/training capability contract for a completed operator."""
    wrapped = model.base_operator.operator_contract
    cap = wrapped.capabilities
    spatial_dim = model.prepared_relation.lift.spatial_dim
    source_geometries = tuple(
        dict.fromkeys((*cap.source_geometries, "abstract", "point_cloud"))
    )
    relations = tuple(
        dict.fromkeys((*cap.source_query_relations, "coincident", "independent"))
    )
    quadrature = "optional" if cap.quadrature == "physical_required" else cap.quadrature
    resolution_transfer = (
        cap.resolution_transfer if model.query_mode == "point" else False
    )
    return ConfiguredOperatorContract(
        architecture="BoundaryCompletedOperator",
        configuration=wrapped.configuration
        + (
            ("base_architecture", wrapped.architecture),
            ("prepared_relation_id", model.prepared_relation.prepared_id),
            ("extractor_id", model.data_extractor.extractor_id),
            ("target_field", model.target_field),
            ("query_name", model.query_name),
            ("query_mode", model.query_mode),
            ("batch_execution", model.batch_execution),
            ("solver_config_id", model.solver_config.config_id),
        ),
        capabilities=replace(
            cap,
            source_geometries=source_geometries,
            spatial_dimensions=(spatial_dim,),
            source_query_relations=relations,
            axis_requirement="none",
            quadrature=quadrature,
            minimum_sources=max(
                cap.minimum_sources, len(model.data_extractor.required_inputs), 1
            ),
            maximum_sources=None,
            resolution_transfer=resolution_transfer,
            autoregressive_rollout=True,
        ),
        training=wrapped.training,
    )


# ---------------------------------------------------------------------------
# Prepared Point Context Evaluators
# ---------------------------------------------------------------------------


@final
class _FallbackBasePointEvaluator(StrictModule):
    """Point evaluator for base operators without ``SupportsPreparedOperatorContext``."""

    base_operator: AbstractOperatorModel
    batch: OperatorBatch = fixed_field()
    query_name: str = eqx.field(static=True)
    target_field: str = eqx.field(static=True)
    channel_shape: tuple[int, ...] = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    eval_key: EvalKey = fixed_field()

    def __init__(
        self,
        base_operator: AbstractOperatorModel,
        batch: OperatorBatch,
        /,
        *,
        query_name: str,
        target_field: str,
        channel_shape: tuple[int, ...],
        spatial_dim: int,
        eval_key: EvalKey,
    ) -> None:
        self.base_operator = base_operator
        self.batch = batch
        self.query_name = query_name
        self.target_field = target_field
        self.channel_shape = channel_shape
        self.spatial_dim = spatial_dim
        self.eval_key = eval_key

    def __call__(self, coordinates: Array, /) -> Array:
        coords = jnp.asarray(coordinates, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"Expected coordinates with trailing size {self.spatial_dim}; "
                f"got shape {coords.shape}."
            )
        point_shape = coords.shape[:-1]
        flat_coords = coords.reshape((-1, self.spatial_dim))
        queries = dict(self.batch.queries)
        queries[self.query_name] = FunctionSamples(values=None, coordinates=flat_coords)
        replaced = OperatorBatch(
            inputs=self.batch.inputs,
            queries=queries,
            case_axes=self.batch.case_axes,
            case_shape=self.batch.case_shape,
        )
        if len(self.base_operator.operator_output_specs) == 1:
            raw = jnp.asarray(
                self.base_operator.__call_operator_batch__(replaced, key=self.eval_key),
                dtype=jnp.float64,
            )
        else:
            raw = jnp.asarray(
                self.base_operator.predict_prevalidated(replaced, key=self.eval_key)
                .field(self.target_field)
                .values,
                dtype=jnp.float64,
            )
        return raw.reshape((*self.batch.case_shape, *point_shape, *self.channel_shape))


@final
class _PreparedCompletedPointContext(StrictModule):
    """Differentiable point evaluator with cached base encoding and completed ``z*``."""

    base_evaluator: Callable[[Array], Array]
    lift: AbstractAffineTraceLift = fixed_field()
    z: Array
    boundary_data: Any
    case_shape: tuple[int, ...] = eqx.field(static=True)
    channel_shape: tuple[int, ...] = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)

    def __init__(
        self,
        base_evaluator: Callable[[Array], Array],
        lift: AbstractAffineTraceLift,
        z: Array,
        boundary_data: Any,
        /,
        *,
        case_shape: tuple[int, ...],
        channel_shape: tuple[int, ...],
        spatial_dim: int,
    ) -> None:
        self.base_evaluator = base_evaluator
        self.lift = lift
        self.z = z
        self.boundary_data = boundary_data
        self.case_shape = case_shape
        self.channel_shape = channel_shape
        self.spatial_dim = spatial_dim

    def __call__(self, coordinates: Array, /) -> Array:
        coords = jnp.asarray(coordinates, dtype=jnp.float64)
        if coords.ndim < 1 or coords.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"Expected coordinates with trailing size {self.spatial_dim}; "
                f"got shape {coords.shape}."
            )
        point_shape = coords.shape[:-1]
        v_raw = jnp.asarray(self.base_evaluator(coords), dtype=jnp.float64)
        expected = (*self.case_shape, *point_shape, *self.channel_shape)
        if v_raw.shape != expected:
            v_raw = v_raw.reshape(expected)
        v_scalar = v_raw[..., 0] if self.channel_shape == (1,) else v_raw
        u_scalar = self.lift.completed_value(coords, self.z, v_scalar, self.boundary_data)
        u_scalar = jnp.broadcast_to(u_scalar, (*self.case_shape, *point_shape)).astype(
            jnp.float64
        )
        if self.channel_shape == (1,):
            return u_scalar[..., None]
        return u_scalar


# ---------------------------------------------------------------------------
# Explicit-Freeze Holder for Offline-Prepared Global Relation
# ---------------------------------------------------------------------------


@final
class _FrozenPreparedRelation(StrictModule, ExplicitFreeze):
    """Explicit-freeze container keeping an offline ``PreparedGlobalRelation`` fixed.

    ``PreparedGlobalRelation`` holds precomputed offline quadrature matrices and
    an immutable ``rhs_evaluator`` callback. Holding it below ``ExplicitFreeze``
    marks all its visible array leaves ``ArrayRole.FIXED`` while authorizing its
    frozen offline evaluator under ``require_declared_callables``.
    """

    relation: PreparedGlobalRelation

    @checked
    def __init__(self, relation: PreparedGlobalRelation, /) -> None:
        self.relation = relation


# ---------------------------------------------------------------------------
# BoundaryCompletedOperator (FONet Neural Operator Completion)
# ---------------------------------------------------------------------------


@final
class BoundaryCompletedOperator(AbstractOperatorModel):
    """Wrap any neural operator with exact differentiable Global Relation completion.

    Given a trainable ``base_operator`` predicting an unconstrained interior field
    ``v_theta(x; d)``, this wrapper completes unknown boundary trace coordinates
    ``z*(theta, d)`` via ``complete_global_relation_batch`` and synthesizes the
    physically completed trial field

        ``u_theta(x; d) = L_0(d)(x) + l(x) @ z*(theta, d) + beta(x) v_theta(x; d)``.

    ``prepared_relation`` is held in ``fixed_field()`` inside an ``ExplicitFreeze``
    container so its precomputed offline quadrature and annihilator arrays remain
    on device while staying excluded from trainable parameters.

    Because ``PreparedGlobalRelation`` carries an offline ``rhs_evaluator``
    closure (and optional user callables for ``nonlinear_term`` or
    ``CallableBoundaryDataExtractor``), ``BoundaryCompletedOperator`` artifacts
    are non-portable and MUST be saved with
    ``save_operator_artifact(..., portable=False, execution_model_factory_id=...)``
    and restored via ``load_trained_operator(..., execution_model_like=...)``.
    """

    __strict_contract__ = True
    operator_architecture = "BoundaryCompletedOperator"
    _operator_contract_builder = staticmethod(_boundary_completed_contract)

    base_operator: AbstractOperatorModel
    _prepared_relation_holder: _FrozenPreparedRelation = fixed_field()
    nonlinear_term: Any
    data_extractor: AbstractBoundaryDataExtractor
    target_field: Identifier = eqx.field(static=True)
    query_name: Identifier | None = eqx.field(static=True)
    query_mode: CompletedOperatorQueryMode = eqx.field(static=True)
    batch_execution: BatchExecutionMode = eqx.field(static=True)
    solver_config: GlobalRelationSolverConfig
    grid_quadrature_indices: Int32[VolumeQuadDim] | None = fixed_field()
    grid_to_volume_weights: Float64[VolumeQuadDim, _GridSiteDim] | None = fixed_field()
    case_conditioned_nonlinear: bool = eqx.field(static=True)
    _nonlinear_arity: int = eqx.field(static=True)
    _max_grid_index: int = eqx.field(static=True)
    operator_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        base_operator: AbstractOperatorModel,
        prepared_relation: PreparedGlobalRelation,
        data_extractor: AbstractBoundaryDataExtractor,
        *,
        nonlinear_term: Any = None,
        case_conditioned_nonlinear: bool | None = None,
        target_field: str | None = None,
        query_name: str | None = None,
        query_mode: CompletedOperatorQueryMode = "point",
        batch_execution: BatchExecutionMode = "vmap",
        solver_config: GlobalRelationSolverConfig | None = None,
        grid_quadrature_indices: ConvertibleToArray | None = None,
        grid_to_volume_weights: ConvertibleToArray | None = None,
        operator_id: str | None = None,
    ) -> None:
        resolved_mode = parse(query_mode, CompletedOperatorQueryMode, "query_mode")
        resolved_exec = parse(batch_execution, BatchExecutionMode, "batch_execution")
        resolved_target, _ = _resolve_target_field(base_operator, target_field)
        resolved_query = (
            None
            if query_name is None
            else parse(
                canonical_identifier(query_name, "query_name"),
                Identifier,
                "query_name",
            )
        )
        if resolved_mode == "grid" and prepared_relation.end_coords is not None:
            raise ValueError(
                "query_mode='grid' does not support PreparedGlobalRelation with "
                "terminal end_coords; use query_mode='point' or stage Global Relations."
            )
        nl_term, case_cond, nl_arity = _resolve_nonlinear_binding(
            nonlinear_term, case_conditioned_nonlinear
        )
        cfg = GlobalRelationSolverConfig() if solver_config is None else solver_config
        indices_arr, weights_arr, max_grid_idx = _validate_grid_mapping(
            resolved_mode,
            prepared_relation.volume_coords.shape[0],
            grid_quadrature_indices,
            grid_to_volume_weights,
        )
        base_arch = (
            base_operator.operator_architecture or type(base_operator).__qualname__
        )
        resolved_id = (
            canonical_identifier(operator_id, "operator_id")
            if operator_id is not None
            else canonical_fingerprint(
                {
                    "kind": "boundary-completed-operator",
                    "base_architecture": base_arch,
                    "prepared_id": prepared_relation.prepared_id,
                    "extractor_id": data_extractor.extractor_id,
                    "target_field": resolved_target,
                    "query_name": resolved_query,
                    "query_mode": resolved_mode,
                    "batch_execution": resolved_exec,
                    "solver_config_id": cfg.config_id,
                    "case_conditioned_nonlinear": case_cond,
                    "has_nonlinear_term": nl_term is not None,
                    "grid_quadrature_indices": (
                        None
                        if indices_arr is None
                        else array_tree_fingerprint(indices_arr)
                    ),
                    "grid_to_volume_weights": (
                        None
                        if weights_arr is None
                        else array_tree_fingerprint(weights_arr)
                    ),
                }
            )
        )
        self.base_operator = base_operator
        self._prepared_relation_holder = _FrozenPreparedRelation(prepared_relation)
        self.nonlinear_term = nl_term
        self.data_extractor = data_extractor
        self.target_field = parse(resolved_target, Identifier, "target_field")
        self.query_name = resolved_query
        self.query_mode = resolved_mode
        self.batch_execution = resolved_exec
        self.solver_config = cfg
        self.grid_quadrature_indices = indices_arr
        self.grid_to_volume_weights = weights_arr
        self.case_conditioned_nonlinear = case_cond
        self._nonlinear_arity = nl_arity
        self._max_grid_index = max_grid_idx
        self.operator_id = parse(resolved_id, Identifier, "operator_id")

    @property
    def in_size(self) -> ModelInputSize:
        """Preserve the wrapped operator's declared input size."""
        return self.base_operator.in_size

    @property
    def out_size(self) -> int | tuple[int, ...] | Literal["scalar"]:
        """Preserve the wrapped operator's declared output size."""
        return self.base_operator.out_size

    @property
    def prepared_relation(self) -> PreparedGlobalRelation:
        """Return the fixed offline-prepared Global Relation operator."""
        return self._prepared_relation_holder.relation

    @property
    def operator_output_specs(self) -> dict[str, OperatorOutputSpec]:
        """Preserve the wrapped operator's statically declared named output fields."""
        return dict(self.base_operator.operator_output_specs)

    def _target_channel_shape(self) -> tuple[int, ...]:
        spec = self.base_operator.operator_output_specs[self.target_field]
        return () if spec.channels == "scalar" else (1,)

    def _resolve_query_name(self, batch: OperatorBatch, /) -> str:
        if self.query_name is None:
            return batch.single_query_name()
        if self.query_name not in batch.queries:
            raise KeyError(
                f"Unknown query {self.query_name!r}; expected one of {tuple(batch.queries)!r}."
            )
        return self.query_name

    def _bound_nonlinear_term(self) -> Callable[..., Any] | None:
        if self.nonlinear_term is None:
            return None
        if self.case_conditioned_nonlinear:

            def _nl_case(u: Array, coords: Array, case_data: Mapping[str, Any]) -> Any:
                return self.nonlinear_term(u, coords, case_data)

            return _nl_case
        if self._nonlinear_arity == 1:

            def _nl_one(u: Array) -> Any:
                return self.nonlinear_term(u)

            return _nl_one

        def _nl_two(u: Array, coords: Array) -> Any:
            return self.nonlinear_term(u, coords)

        return _nl_two

    def _solve_completion_batch(
        self,
        v_at_volume: Array,
        boundary_data: Mapping[str, Any],
        /,
        *,
        v_at_end: Array | None = None,
    ) -> GlobalRelationBatchSolution:
        case_shape = v_at_volume.shape[:-1]
        solver_boundary_data, batched_keys = _resolve_solver_boundary_partition(
            boundary_data,
            case_shape,
            self.data_extractor.shared_boundary_keys(),
        )
        return complete_global_relation_batch(
            self.prepared_relation,
            v_at_volume,
            self._bound_nonlinear_term(),
            solver_boundary_data,
            execution=self.batch_execution,
            config=self.solver_config,
            batched_v_at_end=v_at_end,
            batched_boundary_keys=batched_keys,
        )

    def _prepare_base_point_evaluator(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str,
        field_name: str,
        key: EvalKey,
    ) -> Callable[[Array], Array]:
        if isinstance(self.base_operator, SupportsPreparedOperatorContext):
            return self.base_operator.prepare_point_context(
                batch,
                query_name=query_name,
                field_name=field_name,
                key=key,
            )
        spec = self.base_operator.operator_output_specs[field_name]
        channel_shape = () if spec.channels == "scalar" else (1,)
        return _FallbackBasePointEvaluator(
            self.base_operator,
            batch,
            query_name=query_name,
            target_field=field_name,
            channel_shape=channel_shape,
            spatial_dim=self.prepared_relation.lift.spatial_dim,
            eval_key=key,
        )

    def _eval_base_coords_scalar(
        self,
        base_evaluator: Callable[[Array], Array],
        coords: Array,
        case_shape: tuple[int, ...],
        /,
    ) -> Array:
        v_raw = jnp.asarray(base_evaluator(coords), dtype=jnp.float64)
        v_scalar, _ = _split_scalar_channel(v_raw, case_shape, (coords.shape[0],))
        return v_scalar

    def _eval_base_target_on_batch(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey,
    ) -> tuple[Array, OperatorPrediction | None]:
        if len(self.base_operator.operator_output_specs) == 1:
            return (
                jnp.asarray(
                    self.base_operator.__call_operator_batch__(batch, key=key),
                    dtype=jnp.float64,
                ),
                None,
            )
        base_pred = self.base_operator.predict_prevalidated(batch, key=key)
        return (
            jnp.asarray(base_pred.field(self.target_field).values, dtype=jnp.float64),
            base_pred,
        )

    def _run_point_completion(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str,
        key: EvalKey,
    ) -> tuple[
        Callable[[Array], Array],
        Mapping[str, Any],
        GlobalRelationBatchSolution,
    ]:
        boundary_data = self.data_extractor.extract(batch)
        base_eval = self._prepare_base_point_evaluator(
            batch,
            query_name=query_name,
            field_name=self.target_field,
            key=key,
        )
        v_vol = self._eval_base_coords_scalar(
            base_eval, self.prepared_relation.volume_coords, batch.case_shape
        )
        v_end = (
            None
            if self.prepared_relation.end_coords is None
            else self._eval_base_coords_scalar(
                base_eval, self.prepared_relation.end_coords, batch.case_shape
            )
        )
        solution = self._solve_completion_batch(v_vol, boundary_data, v_at_end=v_end)
        return base_eval, boundary_data, solution

    def _run_grid_completion(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str,
        key: EvalKey,
    ) -> tuple[
        Array,
        bool,
        Mapping[str, Any],
        GlobalRelationBatchSolution,
        OperatorPrediction | None,
    ]:
        boundary_data = self.data_extractor.extract(batch)
        query = batch.query(query_name)
        v_grid_raw, base_pred = self._eval_base_target_on_batch(batch, key=key)
        v_grid_scalar, has_channel = _split_scalar_channel(
            v_grid_raw, batch.case_shape, query.sample_shape
        )
        v_at_vol = _extract_grid_volume_values(
            v_grid_scalar,
            batch.case_shape,
            query.sample_shape,
            self.prepared_relation.volume_coords.shape[0],
            self.grid_quadrature_indices,
            self.grid_to_volume_weights,
            self._max_grid_index,
        )
        solution = self._solve_completion_batch(v_at_vol, boundary_data)
        return v_grid_scalar, has_channel, boundary_data, solution, base_pred

    def _finalize_query_output(
        self,
        query: FunctionSamples,
        z: Array,
        v_scalar: Array,
        boundary_data: Mapping[str, Any],
        case_shape: tuple[int, ...],
        has_channel: bool,
        /,
    ) -> Array:
        per_case_coords = bool(query.geometry_case_shape)
        query_coords = (
            query.coordinates_array(case_shape=case_shape)
            if per_case_coords
            else query.coordinates_array()
        ).astype(jnp.float64)
        spatial_dim = self.prepared_relation.lift.spatial_dim
        if query_coords.shape[-1] != spatial_dim:
            raise ValueError(
                f"Query coordinate dimension {query_coords.shape[-1]} does not match "
                f"prepared_relation.lift.spatial_dim ({spatial_dim})."
            )
        u_scalar = _synthesize_completed_values(
            self.prepared_relation.lift,
            query_coords,
            z,
            v_scalar,
            boundary_data,
            case_shape,
            query.sample_shape,
            per_case_coords,
            shared_keys=self.data_extractor.shared_boundary_keys(),
        )
        u_out = u_scalar[..., None] if has_channel else u_scalar
        return _apply_query_mask(u_out, query, case_shape, has_channel)

    @checked
    def complete_batch(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> GlobalRelationBatchSolution:
        """Solve the Global Relation for ``batch`` and return full per-case evidence."""
        query_name = self._resolve_query_name(batch)
        match self.query_mode:
            case "point":
                _, _, solution = self._run_point_completion(
                    batch, query_name=query_name, key=key
                )
                return solution
            case "grid":
                _, _, _, solution, _ = self._run_grid_completion(
                    batch, query_name=query_name, key=key
                )
                return solution
            case _:
                assert_never(self.query_mode)

    @checked
    def prepare_point_context(
        self,
        batch: OperatorBatch,
        /,
        *,
        query_name: str,
        field_name: str | None,
        key: EvalKey,
    ) -> Callable[[Array], Array]:
        """Cache base branch encoding AND Global Relation completion once per batch."""
        if self.query_mode != "point":
            raise ValueError(
                "BoundaryCompletedOperator.prepare_point_context requires "
                "query_mode='point'."
            )
        if query_name not in batch.queries:
            raise KeyError(
                f"Unknown context query {query_name!r}; expected one of {tuple(batch.queries)!r}."
            )
        if self.query_name is not None and query_name != self.query_name:
            raise ValueError(
                f"BoundaryCompletedOperator is bound to query {self.query_name!r}; "
                f"got {query_name!r}."
            )
        specs = self.operator_output_specs
        resolved_field = (
            self.target_field if field_name is None and len(specs) == 1 else field_name
        )
        if resolved_field is None or resolved_field not in specs:
            raise KeyError(
                f"Unknown output field {field_name!r}; expected one of {tuple(specs)!r}."
            )
        if resolved_field != self.target_field:
            return self._prepare_base_point_evaluator(
                batch,
                query_name=query_name,
                field_name=resolved_field,
                key=key,
            )
        base_eval, boundary_data, solution = self._run_point_completion(
            batch, query_name=query_name, key=key
        )
        z_certified = _require_certified_z(
            solution,
            require_pd=self.solver_config.require_pd_for_least_squares,
        )
        return _PreparedCompletedPointContext(
            base_eval,
            self.prepared_relation.lift,
            z_certified,
            boundary_data,
            case_shape=batch.case_shape,
            channel_shape=self._target_channel_shape(),
            spatial_dim=self.prepared_relation.lift.spatial_dim,
        )

    def _evaluate_completed_field(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey,
    ) -> tuple[Array, str, OperatorPrediction | None]:
        query_name = self._resolve_query_name(batch)
        query = batch.query(query_name)
        require_pd = self.solver_config.require_pd_for_least_squares
        match self.query_mode:
            case "point":
                base_eval, boundary_data, solution = self._run_point_completion(
                    batch, query_name=query_name, key=key
                )
                z_certified = _require_certified_z(solution, require_pd=require_pd)
                base_pred: OperatorPrediction | None = None
                if not query.geometry_case_shape:
                    query_coords = query.coordinates_array().astype(jnp.float64)
                    v_query_raw = jnp.asarray(base_eval(query_coords), dtype=jnp.float64)
                else:
                    v_query_raw, base_pred = self._eval_base_target_on_batch(
                        batch, key=key
                    )
                v_scalar, has_channel = _split_scalar_channel(
                    v_query_raw, batch.case_shape, query.sample_shape
                )
                u_out = self._finalize_query_output(
                    query,
                    z_certified,
                    v_scalar,
                    boundary_data,
                    batch.case_shape,
                    has_channel,
                )
                return u_out, query_name, base_pred
            case "grid":
                (
                    v_grid_scalar,
                    has_channel,
                    boundary_data,
                    solution,
                    base_pred,
                ) = self._run_grid_completion(batch, query_name=query_name, key=key)
                z_certified = _require_certified_z(solution, require_pd=require_pd)
                u_out = self._finalize_query_output(
                    query,
                    z_certified,
                    v_grid_scalar,
                    boundary_data,
                    batch.case_shape,
                    has_channel,
                )
                return u_out, query_name, base_pred
            case _:
                assert_never(self.query_mode)

    @checked
    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        values, _, _ = self._evaluate_completed_field(batch, key=key)
        return values

    @checked
    def __call__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        return self.__call_operator_batch__(batch, key=key)

    @checked
    def predict_prevalidated(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> OperatorPrediction:
        specs = self.operator_output_specs
        values, query_name, cached_base_pred = self._evaluate_completed_field(
            batch, key=key
        )
        if len(specs) == 1:
            return OperatorPrediction.from_field(
                self.target_field,
                values,
                query_name,
                batch.query(query_name),
                spec=specs[self.target_field],
                case_axes=batch.case_axes,
                case_shape=batch.case_shape,
            )
        base_pred = (
            self.base_operator.predict_prevalidated(batch, key=key)
            if cached_base_pred is None
            else cached_base_pred
        )
        fields = dict(base_pred.fields)
        fields[self.target_field] = OperatorFieldBatch(
            values,
            query_name=query_name,
            spec=specs[self.target_field],
        )
        return OperatorPrediction(
            fields,
            batch.queries,
            case_axes=batch.case_axes,
            case_shape=batch.case_shape,
        )

    def _value_regularity(self) -> DerivativeRegularity | None:
        base_reg = model_regularity(self.base_operator)
        return sum_regularity((SMOOTH, product_regularity((SMOOTH, base_reg))))

    def model_execution_contract(self) -> ModelExecutionContract:
        base_contract = self.base_operator.model_execution_contract()
        if base_contract.execution.host_only:
            return self._execution_contract(
                DerivativeContract(route=DerivativeRoute.STOPPED),
                execution=base_contract.execution,
            )
        return network_execution_contract(self, self._value_regularity())


__all__ = [
    "AbstractBoundaryDataExtractor",
    "BoundaryCompletedOperator",
    "CallableBoundaryDataExtractor",
    "CompletedOperatorQueryMode",
    "MappingBoundaryDataExtractor",
]
