#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Space-time multi-window Global Relation adapter for causal window training."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import math
from collections.abc import Callable, Mapping
from types import CodeType, FunctionType, MethodType, ModuleType
from typing import Any, assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from .._trainable import (
    combine_parameters,
    ExplicitFreeze,
    NonTrainableState,
    partition_parameters,
)
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
    real_number_array,
)
from ..conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from ..domain import AbstractScalarDomain, DomainFunction
from ..enforcement import (
    BoundaryPatchQuadrature,
    CompletionRule,
    EnforcementProgram,
    EnforcementSpec,
    GlobalRelationCompletion,
    GlobalRelationEvidence,
    GlobalRelationPlan,
    prepare_global_relation,
    PreparedGlobalRelation,
    VolumeQuadrature,
)
from ..equations import (
    AbstractGreenIdentity,
    BoundaryPartition,
    EvolutionGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from ..equations.trefftz import (
    AbstractTrefftzBasis,
    evaluate_trefftz_traces,
    SupportsTraceEvaluation,
)
from ..geometry import AbstractAffineTraceLift, SpaceTimeIncrementalLift
from ..operators.differential._runtime import derivative_runtime_context
from ..typing import (
    as_array,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    parse,
    PRNGKey,
    Scope,
    Size,
)
from ._functional_solver import FunctionalSolver
from ._functional_windows import FunctionalWindowAdapter


# ---------------------------------------------------------------------------
# Nominal Dimensions & Type Aliases
# ---------------------------------------------------------------------------


class NestedWindowDim(Dim, minimum=1):
    """Number of nested temporal horizons within one physical time window."""


class SeamProbeDim(Dim, minimum=1):
    """Number of spatial probe points used to evaluate inter-window seams."""


class SpatialCoordDim(Dim, minimum=1):
    """Spatial coordinate dimension of a space-time Global Relation window."""


type WindowBuilderFn = Callable[
    [
        int,
        tuple[Array, Array],
        Callable[[Array], Array],
        Mapping[str, DomainFunction] | None,
    ],
    "GlobalRelationWindowProblem",
]

_GATE_ZERO_TOLERANCE = 1e-10


# ---------------------------------------------------------------------------
# Quadrature & Trace Helpers
# ---------------------------------------------------------------------------


def _code_identity(code: CodeType, seen: set[int], /) -> dict[str, Any]:
    return {
        "kind": "code",
        "code_hex": code.co_code.hex(),
        "names": list(code.co_names),
        "varnames": list(code.co_varnames),
        "freevars": list(code.co_freevars),
        "consts": [_value_identity(item, seen) for item in code.co_consts],
    }


def _callable_payload_record(
    fn: FunctionType | MethodType | functools.partial[Any],
    seen: set[int],
    /,
) -> dict[str, Any]:
    if isinstance(fn, functools.partial):
        return {
            "kind": "partial",
            "func": _value_identity(fn.func, seen),
            "args": _value_identity(fn.args, seen),
            "keywords": _value_identity(fn.keywords, seen),
        }
    if isinstance(fn, MethodType):
        return {
            "kind": "method",
            "func": _value_identity(fn.__func__, seen),
            "self": _value_identity(fn.__self__, seen),
        }
    closure = [
        [name, _value_identity(cell.cell_contents, seen)]
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True)
    ]
    return {
        "kind": "function",
        "module": fn.__module__,
        "qualname": fn.__qualname__,
        "code": _code_identity(fn.__code__, seen),
        "defaults": _value_identity(fn.__defaults__, seen),
        "kwdefaults": _value_identity(fn.__kwdefaults__, seen),
        "closure": closure,
    }


def _scalar_or_leaf_identity(value: Any, /) -> tuple[bool, Any]:
    if value is None or isinstance(value, (bool, int, str)):
        return True, value
    if isinstance(value, float):
        if math.isfinite(value):
            return True, value
        return True, ["nonfinite-float", str(value)]
    if isinstance(value, complex):
        return True, ["complex", str(value.real), str(value.imag)]
    if isinstance(value, bytes):
        return True, ["bytes", value.hex()]
    if isinstance(value, (np.number, np.ndarray, Array)):
        return True, array_tree_fingerprint(value)
    if isinstance(value, ModuleType):
        return True, ["module", value.__name__]
    if isinstance(value, type):
        return True, ["type", f"{value.__module__}.{value.__qualname__}"]
    return False, None


def _value_identity(value: Any, seen: set[int], /) -> Any:
    handled, leaf = _scalar_or_leaf_identity(value)
    if handled:
        return leaf
    obj_id = id(value)
    if obj_id in seen:
        return ["cycle", type(value).__module__, type(value).__qualname__]
    seen.add(obj_id)
    if isinstance(value, CodeType):
        out: Any = _code_identity(value, seen)
    elif isinstance(value, (FunctionType, MethodType, functools.partial)):
        out = _callable_payload_record(value, seen)
    elif isinstance(value, (tuple, list)):
        out = [_value_identity(item, seen) for item in value]
    elif isinstance(value, (set, frozenset)):
        encoded = [_value_identity(item, seen) for item in value]
        out = {
            "kind": "frozenset" if isinstance(value, frozenset) else "set",
            "items": sorted(encoded, key=canonical_fingerprint),
        }
    elif isinstance(value, Mapping):
        out = [
            [str(k), _value_identity(v, seen)]
            for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))
        ]
    elif isinstance(value, StrictModule):
        out = {
            "kind": "strict-module",
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": [
                [
                    field.name,
                    _value_identity(object.__getattribute__(value, field.name), seen),
                ]
                for field in dataclasses.fields(value)
            ],
        }
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        owner = type(value)
        out = {
            "kind": "dataclass",
            "type": f"{owner.__module__}.{owner.__qualname__}",
            "fields": sorted(
                (
                    [
                        field.name,
                        _value_identity(object.__getattribute__(value, field.name), seen),
                    ]
                    for field in dataclasses.fields(value)
                ),
                key=lambda pair: str(pair[0]),
            ),
        }
    else:
        owner = type(value)
        out = {
            "kind": "opaque-object",
            "type": f"{owner.__module__}.{owner.__qualname__}",
            "object_id": obj_id,
        }
    seen.discard(obj_id)
    return out


def _callable_identity(fn: Callable[..., Any], /) -> str:
    return canonical_fingerprint(_value_identity(fn, set()))


def _positional_arity(fn: Callable[..., Any], /) -> int | None:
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


def _gauss_legendre_interval(
    a: float,
    b: float,
    order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    return (
        (mid + half * nodes).astype(np.float64),
        (half * weights).astype(np.float64),
    )


def _evaluate_basis_batch(basis: AbstractTrefftzBasis, coords: Array, /) -> Array:
    if isinstance(basis, SupportsTraceEvaluation):
        return jnp.asarray(basis.evaluate(coords), dtype=jnp.float64)
    return jax.vmap(lambda pt: jnp.asarray(basis.evaluate(pt), dtype=jnp.float64))(coords)


def _component_to_lift_trace_kind(component: TraceComponent, /) -> str | None:
    match component.kind:
        case "dirichlet":
            return "dirichlet"
        case "neumann":
            return "neumann"
        case "laplacian":
            return "laplacian"
        case "normal_laplacian":
            return "normal_laplacian"
        case "derivative":
            if component.order == 0:
                return "dirichlet"
            if component.order in (1, 2, 3):
                return f"derivative_{component.order}"
            return None
        case "conormal" | "robin":
            return None
        case _:
            assert_never(component.kind)


def _has_conservative_flux(identity: EvolutionGreenIdentity, /) -> bool:
    spatial = identity.spatial_identity
    return (
        isinstance(spatial, OrderR1DGreenIdentity)
        and spatial.conservative_flux is not None
    )


def _lookup_prescribed_spec(
    boundary_data: Mapping[Any, Any],
    patch: str,
    label: str,
    /,
) -> tuple[bool, Any]:
    prescribed_block = boundary_data.get("prescribed")
    if isinstance(prescribed_block, Mapping):
        if (patch, label) in prescribed_block:
            return True, prescribed_block[(patch, label)]
        patch_entry = prescribed_block.get(patch)
        if isinstance(patch_entry, Mapping) and label in patch_entry:
            return True, patch_entry[label]
    patch_map = boundary_data.get(patch)
    if isinstance(patch_map, Mapping) and label in patch_map:
        return True, patch_map[label]
    if (patch, label) in boundary_data:
        return True, boundary_data[(patch, label)]
    colon_key = f"{patch}:{label}"
    if colon_key in boundary_data:
        return True, boundary_data[colon_key]
    if label in boundary_data:
        return True, boundary_data[label]
    return False, None


def _eval_prescribed_spec(spec: Any, coords: Array, normals: Array, /) -> Array:
    n_pts = coords.shape[0]
    if callable(spec):
        arity = _positional_arity(spec)
        raw = spec(coords) if arity == 1 else spec(coords, normals)
        arr = jnp.asarray(raw, dtype=jnp.float64)
    else:
        arr = jnp.asarray(spec, dtype=jnp.float64)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_pts,))
    if arr.shape == (n_pts, 1):
        return arr[:, 0]
    if arr.shape == (n_pts,):
        return arr
    raise ValueError(
        f"Prescribed boundary trace must have shape ({n_pts},), ({n_pts}, 1), or (); "
        f"got {arr.shape}."
    )


def _spacetime_product_coords(
    spatial_coords: np.ndarray,
    time_nodes: np.ndarray,
    /,
) -> np.ndarray:
    n_t = time_nodes.shape[0]
    n_x, d_x = spatial_coords.shape
    x_grid = np.broadcast_to(spatial_coords[None, :, :], (n_t, n_x, d_x))
    t_grid = np.broadcast_to(time_nodes[:, None, None], (n_t, n_x, 1))
    return np.concatenate((x_grid, t_grid), axis=-1).reshape((n_t * n_x, d_x + 1))


def _spacetime_patch_quadrature(
    spatial_patch: BoundaryPatchQuadrature,
    time_nodes: np.ndarray,
    time_weights: np.ndarray,
    t0: float,
    t1: float,
    aux_time_modes: int,
    required_aux: tuple[TraceComponent, ...],
    /,
) -> BoundaryPatchQuadrature:
    n_t = time_nodes.shape[0]
    sp_coords = np.asarray(spatial_patch.coords, dtype=np.float64)
    sp_normals = np.asarray(spatial_patch.normals, dtype=np.float64)
    sp_weights = np.asarray(spatial_patch.weights, dtype=np.float64)
    n_b, d_n = sp_normals.shape

    st_coords = _spacetime_product_coords(sp_coords, time_nodes)
    st_normals = np.broadcast_to(sp_normals[None, :, :], (n_t, n_b, d_n)).reshape(
        (n_t * n_b, d_n)
    )
    st_weights = (time_weights[:, None] * sp_weights[None, :]).reshape((n_t * n_b,))

    tau_glob = 2.0 * (time_nodes - t0) / (t1 - t0) - 1.0
    leg_t = np.polynomial.legendre.legvander(tau_glob, aux_time_modes - 1).astype(
        np.float64
    )
    st_aux: dict[str, np.ndarray] = {}
    for comp in required_aux:
        if comp.label not in spatial_patch.aux_bases:
            raise ValueError(
                f"Spatial boundary quadrature is missing auxiliary basis for {comp.label!r}."
            )
    for label, raw_basis in spatial_patch.aux_bases.items():
        sp_basis = np.asarray(raw_basis, dtype=np.float64)
        m_s = sp_basis.shape[1]
        # Tensor product ordered (time_node, bnd_point) x (spatial_mode, time_mode).
        kron = sp_basis[None, :, :, None] * leg_t[:, None, None, :]
        st_aux[label] = kron.reshape((n_t * n_b, m_s * aux_time_modes))

    return BoundaryPatchQuadrature(
        st_coords,
        st_normals,
        st_weights,
        aux_bases=st_aux if st_aux else None,
    )


def _validate_spatial_boundary_map(
    spatial_boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
    partition: BoundaryPartition,
    spatial_dim: int,
    /,
) -> frozendict[str, BoundaryPatchQuadrature]:
    if not isinstance(spatial_boundary_quadrature, Mapping):
        raise TypeError(
            "spatial_boundary_quadrature must map patch names to BoundaryPatchQuadrature."
        )
    expected = set(partition.patch_order)
    provided = set(spatial_boundary_quadrature.keys())
    if provided != expected:
        raise ValueError(
            f"spatial_boundary_quadrature keys {sorted(provided)} must match "
            f"partition.patch_order {list(partition.patch_order)}."
        )
    normalized: dict[str, BoundaryPatchQuadrature] = {}
    for patch in partition.patch_order:
        quad = spatial_boundary_quadrature[patch]
        if not isinstance(quad, BoundaryPatchQuadrature):
            raise TypeError(
                f"spatial_boundary_quadrature[{patch!r}] must be BoundaryPatchQuadrature; "
                f"got {type(quad).__name__}."
            )
        if quad.coords.shape[1] != spatial_dim or quad.normals.shape[1] != spatial_dim:
            raise ValueError(
                f"spatial_boundary_quadrature[{patch!r}] must have spatial dim "
                f"{spatial_dim}; got coords={quad.coords.shape}, normals={quad.normals.shape}."
            )
        normalized[patch] = quad
    return frozendict(normalized)


# ---------------------------------------------------------------------------
# Space-Time Window Plan & Nested Multi-Horizon Preparation
# ---------------------------------------------------------------------------


@final
class SpaceTimeWindowPlan(StrictModule, NonTrainableState):
    """Declarative space-time Global Relation plan over nested horizons ``tau_l``."""

    __strict_contract__ = True

    green_identity: EvolutionGreenIdentity
    partition: BoundaryPartition
    test_basis: AbstractTrefftzBasis
    lift: SpaceTimeIncrementalLift
    spatial_volume_quadrature: VolumeQuadrature
    spatial_boundary_quadrature: frozendict[str, BoundaryPatchQuadrature]
    volume_quadrature: VolumeQuadrature
    boundary_quadrature: frozendict[str, BoundaryPatchQuadrature]
    terminal_quadrature: VolumeQuadrature
    initial_quadrature: VolumeQuadrature
    subwindow_time_nodes: tuple[Array, ...]
    subwindow_time_weights: tuple[Array, ...]
    t_start: float = eqx.field(static=True)
    t_end: float = eqx.field(static=True)
    window_ends: tuple[float, ...] = eqx.field(static=True)
    num_nested_windows: Size[NestedWindowDim] = eqx.field(static=True)
    time_quadrature_order: int = eqx.field(static=True)
    auxiliary_time_modes: int = eqx.field(static=True)
    rule: CompletionRule = eqx.field(static=True)
    is_linear: bool = eqx.field(static=True)
    annihilator_rcond: float = eqx.field(static=True)
    max_unknowns: int = eqx.field(static=True)
    max_tests: int = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    def as_single_horizon_plan(self) -> GlobalRelationPlan:
        """Build the single-horizon ``GlobalRelationPlan`` over ``[t_start, t_end]``."""
        return GlobalRelationPlan(
            green_identity=self.green_identity,
            partition=self.partition,
            test_basis=self.test_basis,
            lift=self.lift,
            volume_quadrature=self.volume_quadrature,
            boundary_quadrature=self.boundary_quadrature,
            terminal_quadrature=self.terminal_quadrature,
            initial_quadrature=self.initial_quadrature,
            rule=self.rule,
            is_linear=self.is_linear,
            annihilator_rcond=self.annihilator_rcond,
            max_unknowns=self.max_unknowns,
            max_tests=self.max_tests,
        )

    def prepare(self) -> PreparedGlobalRelation:
        """Assemble and certify the nested multi-horizon ``PreparedGlobalRelation``."""
        return prepare_spacetime_global_relation(self)


def _build_spacetime_quadratures(
    spatial_volume_quadrature: VolumeQuadrature,
    sp_bnd: Mapping[str, BoundaryPatchQuadrature],
    partition: BoundaryPartition,
    t0: float,
    t1: float,
    window_ends: tuple[float, ...],
    q_order: int,
    aux_modes: int,
    /,
) -> tuple[
    VolumeQuadrature,
    frozendict[str, BoundaryPatchQuadrature],
    tuple[Array, ...],
    tuple[Array, ...],
]:
    slab_edges = (t0, *window_ends)
    slab_nodes_np: list[np.ndarray] = []
    slab_weights_np: list[np.ndarray] = []
    for idx in range(len(window_ends)):
        tn, tw = _gauss_legendre_interval(slab_edges[idx], slab_edges[idx + 1], q_order)
        slab_nodes_np.append(tn)
        slab_weights_np.append(tw)

    all_t = np.concatenate(slab_nodes_np, axis=0)
    all_wt = np.concatenate(slab_weights_np, axis=0)

    sp_vol_c = np.asarray(spatial_volume_quadrature.coords, dtype=np.float64)
    sp_vol_w = np.asarray(spatial_volume_quadrature.weights, dtype=np.float64)
    st_vol_coords = _spacetime_product_coords(sp_vol_c, all_t)
    st_vol_weights = (all_wt[:, None] * sp_vol_w[None, :]).reshape((-1,))
    st_vol_quad = VolumeQuadrature(st_vol_coords, st_vol_weights)

    st_bnd_quad = frozendict(
        {
            patch: _spacetime_patch_quadrature(
                sp_bnd[patch],
                all_t,
                all_wt,
                t0,
                t1,
                aux_modes,
                partition.unknown_auxiliary[patch],
            )
            for patch in partition.patch_order
        }
    )
    sub_nodes = tuple(jnp.asarray(arr, dtype=jnp.float64) for arr in slab_nodes_np)
    sub_weights = tuple(jnp.asarray(arr, dtype=jnp.float64) for arr in slab_weights_np)
    return st_vol_quad, st_bnd_quad, sub_nodes, sub_weights


def _fingerprint_spacetime_plan(
    *,
    evo_identity: EvolutionGreenIdentity,
    partition: BoundaryPartition,
    test_basis: AbstractTrefftzBasis,
    st_lift: SpaceTimeIncrementalLift,
    spatial_volume_quadrature: VolumeQuadrature,
    sp_bnd: Mapping[str, BoundaryPatchQuadrature],
    num_nested_windows: int,
    time_quadrature_order: int,
    auxiliary_time_modes: int,
    rule: CompletionRule,
    is_linear: bool,
    annihilator_rcond: float,
    max_unknowns: int,
    max_tests: int,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "spacetime-global-relation-window-plan",
            "identity_id": evo_identity.identity_id,
            "partition_id": partition.partition_id,
            "test_basis_id": test_basis.basis_id,
            "lift_id": st_lift.lift_id,
            "spatial_volume": array_tree_fingerprint(
                (spatial_volume_quadrature.coords, spatial_volume_quadrature.weights)
            ),
            "spatial_boundary": [
                {
                    "patch": patch,
                    "quad": array_tree_fingerprint(
                        (
                            sp_bnd[patch].coords,
                            sp_bnd[patch].normals,
                            sp_bnd[patch].weights,
                        )
                    ),
                    "aux_bases": [
                        {
                            "label": label,
                            "basis": array_tree_fingerprint(
                                sp_bnd[patch].aux_bases[label]
                            ),
                        }
                        for label in sorted(sp_bnd[patch].aux_bases)
                    ],
                }
                for patch in partition.patch_order
            ],
            "num_nested_windows": num_nested_windows,
            "time_quadrature_order": time_quadrature_order,
            "auxiliary_time_modes": auxiliary_time_modes,
            "rule": rule,
            "is_linear": is_linear,
            "annihilator_rcond": annihilator_rcond,
            "max_unknowns": max_unknowns,
            "max_tests": max_tests,
        }
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _ValidatedSpaceTimePlanConfig:
    t_start: float
    t_end: float
    num_nested_windows: int
    num_time_modes: int
    time_quadrature_order: int
    auxiliary_time_modes: int
    rule: CompletionRule
    annihilator_rcond: float
    max_unknowns: int
    max_tests: int
    spatial_boundary_quadrature: frozendict[str, BoundaryPatchQuadrature]


def _validate_spacetime_plan_inputs(
    *,
    spatial_identity: AbstractGreenIdentity,
    partition: BoundaryPartition,
    test_basis: AbstractTrefftzBasis,
    spatial_lift: AbstractAffineTraceLift,
    spatial_volume_quadrature: VolumeQuadrature,
    spatial_boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
    t_start: float,
    t_end: float,
    num_nested_windows: int,
    num_time_modes: int,
    time_quadrature_order: int,
    auxiliary_time_modes: int | None,
    rule: CompletionRule,
    is_linear: bool,
    annihilator_rcond: float,
    max_unknowns: int,
    max_tests: int,
) -> _ValidatedSpaceTimePlanConfig:
    if isinstance(spatial_identity, EvolutionGreenIdentity):
        raise ValueError(
            "build_spacetime_window_plan requires a spatial AbstractGreenIdentity."
        )
    if isinstance(spatial_lift, SpaceTimeIncrementalLift):
        raise ValueError(
            "build_spacetime_window_plan requires a spatial lift, not SpaceTimeIncrementalLift."
        )
    t0 = finite_real_scalar(t_start, "t_start")
    t1 = finite_real_scalar(t_end, "t_end")
    if t1 <= t0:
        raise ValueError(
            f"build_spacetime_window_plan requires t_end > t_start; got [{t0}, {t1}]."
        )
    n_nested = positive_integer(num_nested_windows, "num_nested_windows")
    p_time = positive_integer(num_time_modes, "num_time_modes")
    q_order = positive_integer(time_quadrature_order, "time_quadrature_order")
    aux_modes = (
        p_time
        if auxiliary_time_modes is None
        else positive_integer(auxiliary_time_modes, "auxiliary_time_modes")
    )
    rule_ = parse(rule, CompletionRule, "rule")
    if not isinstance(is_linear, bool):
        raise TypeError("is_linear must be boolean.")
    rcond = finite_real_scalar(annihilator_rcond, "annihilator_rcond")
    if not 0.0 <= rcond < 1.0:
        raise ValueError("annihilator_rcond must lie in [0, 1).")
    max_u = positive_integer(max_unknowns, "max_unknowns")
    max_t = positive_integer(max_tests, "max_tests")

    d_space = spatial_identity.spatial_dim
    if spatial_lift.spatial_dim != d_space:
        raise ValueError(
            f"spatial_lift.spatial_dim ({spatial_lift.spatial_dim}) must match "
            f"spatial_identity.spatial_dim ({d_space})."
        )
    if test_basis.dimension != d_space + 1:
        raise ValueError(
            f"test_basis.dimension ({test_basis.dimension}) must equal space-time dim "
            f"{d_space + 1}."
        )
    if spatial_volume_quadrature.coords.shape[1] != d_space:
        raise ValueError(
            f"spatial_volume_quadrature.coords dim "
            f"({spatial_volume_quadrature.coords.shape[1]}) must equal {d_space}."
        )
    sp_bnd = _validate_spatial_boundary_map(
        spatial_boundary_quadrature, partition, d_space
    )
    return _ValidatedSpaceTimePlanConfig(
        t_start=t0,
        t_end=t1,
        num_nested_windows=n_nested,
        num_time_modes=p_time,
        time_quadrature_order=q_order,
        auxiliary_time_modes=aux_modes,
        rule=rule_,
        annihilator_rcond=rcond,
        max_unknowns=max_u,
        max_tests=max_t,
        spatial_boundary_quadrature=sp_bnd,
    )


@checked
def build_spacetime_window_plan(
    *,
    spatial_identity: AbstractGreenIdentity,
    partition: BoundaryPartition,
    test_basis: AbstractTrefftzBasis,
    spatial_lift: AbstractAffineTraceLift,
    spatial_volume_quadrature: VolumeQuadrature,
    spatial_boundary_quadrature: Mapping[str, BoundaryPatchQuadrature],
    t_start: float,
    t_end: float,
    num_nested_windows: int = 1,
    num_time_modes: int = 4,
    time_quadrature_order: int = 8,
    auxiliary_time_modes: int | None = None,
    rule: CompletionRule = "projected",
    is_linear: bool = False,
    annihilator_rcond: float = 1e-12,
    max_unknowns: int = 1024,
    max_tests: int = 4096,
) -> SpaceTimeWindowPlan:
    """Build a nested space-time Global Relation plan over ``tau_l = t_0 + l (t_1 - t_0) / L``."""
    cfg = _validate_spacetime_plan_inputs(
        spatial_identity=spatial_identity,
        partition=partition,
        test_basis=test_basis,
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=spatial_volume_quadrature,
        spatial_boundary_quadrature=spatial_boundary_quadrature,
        t_start=t_start,
        t_end=t_end,
        num_nested_windows=num_nested_windows,
        num_time_modes=num_time_modes,
        time_quadrature_order=time_quadrature_order,
        auxiliary_time_modes=auxiliary_time_modes,
        rule=rule,
        is_linear=is_linear,
        annihilator_rcond=annihilator_rcond,
        max_unknowns=max_unknowns,
        max_tests=max_tests,
    )

    dt = cfg.t_end - cfg.t_start
    window_ends = tuple(
        cfg.t_start + (idx + 1) * dt / cfg.num_nested_windows
        for idx in range(cfg.num_nested_windows - 1)
    ) + (cfg.t_end,)
    evo_identity = EvolutionGreenIdentity(
        spatial_identity, window_ends, t_start=cfg.t_start
    )
    partition.validate_against_identity(evo_identity)
    st_lift = SpaceTimeIncrementalLift(
        spatial_lift,
        t0=cfg.t_start,
        t1=cfg.t_end,
        num_time_modes=cfg.num_time_modes,
    )

    if st_lift.num_unknowns > cfg.max_unknowns:
        raise ValueError(
            f"lift.num_unknowns ({st_lift.num_unknowns}) exceeds "
            f"max_unknowns={cfg.max_unknowns}."
        )
    total_tests = cfg.num_nested_windows * test_basis.rank
    if total_tests > cfg.max_tests:
        raise ValueError(
            f"Nested test count {total_tests} ({cfg.num_nested_windows} x "
            f"{test_basis.rank}) exceeds max_tests={cfg.max_tests}."
        )

    st_vol_quad, st_bnd_quad, sub_nodes, sub_weights = _build_spacetime_quadratures(
        spatial_volume_quadrature,
        cfg.spatial_boundary_quadrature,
        partition,
        cfg.t_start,
        cfg.t_end,
        window_ends,
        cfg.time_quadrature_order,
        cfg.auxiliary_time_modes,
    )
    plan_id = _fingerprint_spacetime_plan(
        evo_identity=evo_identity,
        partition=partition,
        test_basis=test_basis,
        st_lift=st_lift,
        spatial_volume_quadrature=spatial_volume_quadrature,
        sp_bnd=cfg.spatial_boundary_quadrature,
        num_nested_windows=cfg.num_nested_windows,
        time_quadrature_order=cfg.time_quadrature_order,
        auxiliary_time_modes=cfg.auxiliary_time_modes,
        rule=cfg.rule,
        is_linear=is_linear,
        annihilator_rcond=cfg.annihilator_rcond,
        max_unknowns=cfg.max_unknowns,
        max_tests=cfg.max_tests,
    )

    return SpaceTimeWindowPlan(
        green_identity=evo_identity,
        partition=partition,
        test_basis=test_basis,
        lift=st_lift,
        spatial_volume_quadrature=spatial_volume_quadrature,
        spatial_boundary_quadrature=cfg.spatial_boundary_quadrature,
        volume_quadrature=st_vol_quad,
        boundary_quadrature=st_bnd_quad,
        terminal_quadrature=spatial_volume_quadrature,
        initial_quadrature=spatial_volume_quadrature,
        subwindow_time_nodes=sub_nodes,
        subwindow_time_weights=sub_weights,
        t_start=cfg.t_start,
        t_end=cfg.t_end,
        window_ends=window_ends,
        num_nested_windows=cfg.num_nested_windows,
        time_quadrature_order=cfg.time_quadrature_order,
        auxiliary_time_modes=cfg.auxiliary_time_modes,
        rule=cfg.rule,
        is_linear=is_linear,
        annihilator_rcond=cfg.annihilator_rcond,
        max_unknowns=cfg.max_unknowns,
        max_tests=cfg.max_tests,
        plan_id=plan_id,
    )


def _verify_spacetime_gate_preservation(plan: SpaceTimeWindowPlan, /) -> None:
    spatial_id = plan.green_identity.spatial_identity
    spatial_lift = plan.lift.spatial_lift
    for patch in plan.partition.patch_order:
        encoded = tuple(
            comp
            for comp in plan.partition.unknown_encoded[patch]
            if comp.order >= spatial_lift.gate_vanishing_order
        )
        if not encoded:
            continue
        sp_quad = plan.spatial_boundary_quadrature[patch]
        gate_traces = spatial_id.extract_cauchy_traces(
            spatial_lift.gate, sp_quad.coords, sp_quad.normals
        )
        for comp in encoded:
            for trace_comp in spatial_id.cauchy_traces:
                if trace_comp.order > comp.order:
                    continue
                vals = np.asarray(gate_traces[trace_comp.label], dtype=np.float64)
                defect = float(np.max(np.abs(vals)))
                if defect > _GATE_ZERO_TOLERANCE:
                    raise ValueError(
                        f"Lift gate vanishes insufficiently on patch {patch!r} for "
                        f"unknown_encoded trace {comp.label!r} (order={comp.order}, "
                        f"max gate trace defect={defect:.3e})."
                    )


def _extract_spacetime_lift_basis_trace(
    lift: SpaceTimeIncrementalLift,
    identity: EvolutionGreenIdentity,
    component: TraceComponent,
    coords: Array,
    spatial_normals: Array,
    /,
) -> Array:
    n_b = coords.shape[0]
    m = lift.num_unknowns
    if m == 0:
        return jnp.zeros((n_b, 0), dtype=jnp.float64)
    lift_kind = _component_to_lift_trace_kind(component)
    x = coords[:, :-1]
    t = coords[:, -1]
    if lift_kind is not None:
        sp_val = lift.spatial_lift.basis_traces(x, spatial_normals, (lift_kind,))[
            lift_kind
        ]
        psi_t = lift.temporal_basis(t)
        return (
            (sp_val[:, :, None] * psi_t[:, None, :]).reshape((n_b, m)).astype(jnp.float64)
        )
    spatial_id = identity.spatial_identity

    def _at_pt(pt_xt: Array, n_x: Array) -> Array:
        x_pt = pt_xt[:-1]
        t_pt = pt_xt[-1:]

        def _slice(xv: Array) -> Array:
            return lift.basis(jnp.concatenate((xv, t_pt), axis=0))

        return spatial_id.extract_cauchy_traces(_slice, x_pt[None, :], n_x[None, :])[
            component.label
        ][0]

    return jax.vmap(_at_pt)(coords, spatial_normals).astype(jnp.float64)


def _assemble_nested_patch_operators(
    plan: SpaceTimeWindowPlan,
    /,
) -> tuple[
    Array,
    Array,
    tuple[
        tuple[
            str,
            BoundaryPatchQuadrature,
            BoundaryPatchQuadrature,
            Array,
            frozendict[str, Array],
        ],
        ...,
    ],
]:
    """Assemble stacked nested-horizon ``B`` and ``B_prime`` and slab-shaped caches."""
    n_nested = plan.num_nested_windows
    q_t = plan.time_quadrature_order
    p = plan.test_basis.rank
    m = plan.lift.num_unknowns

    b_slabs = jnp.zeros((n_nested, p, m), dtype=jnp.float64)
    bp_blocks: list[Array] = []
    patch_cache: list[
        tuple[
            str,
            BoundaryPatchQuadrature,
            BoundaryPatchQuadrature,
            Array,
            frozendict[str, Array],
        ]
    ] = []

    for patch in plan.partition.patch_order:
        st_quad = plan.boundary_quadrature[patch]
        sp_quad = plan.spatial_boundary_quadrature[patch]
        n_b = sp_quad.coords.shape[0]
        per_slab = q_t * n_b
        phi_traces = evaluate_trefftz_traces(
            plan.test_basis,
            st_quad.coords,
            st_quad.normals,
            plan.green_identity.required_test_traces,
        )
        conc_weights = plan.green_identity.concomitant_weights(
            phi_traces, st_quad.normals, st_quad.coords
        )
        weighted_slab_conc: dict[str, Array] = {}
        for comp in plan.green_identity.cauchy_traces:
            w_raw = jnp.asarray(conc_weights[comp.label], dtype=jnp.float64)
            if w_raw.ndim == 1:
                w_raw = w_raw[:, None]
            # Shape (L, p, q_t * n_b): slab r, test j, boundary-time point q.
            weighted = (st_quad.weights[:, None] * w_raw).reshape((n_nested, per_slab, p))
            weighted_slab_conc[comp.label] = jnp.swapaxes(weighted, 1, 2)

        for comp in plan.partition.unknown_encoded[patch]:
            if m > 0:
                lift_trace = _extract_spacetime_lift_basis_trace(
                    plan.lift,
                    plan.green_identity,
                    comp,
                    st_quad.coords,
                    st_quad.normals,
                ).reshape((n_nested, per_slab, m))
                b_slabs = b_slabs + jnp.matmul(weighted_slab_conc[comp.label], lift_trace)

        for comp in plan.partition.unknown_auxiliary[patch]:
            aux_b = st_quad.aux_bases[comp.label]
            m_aux = aux_b.shape[1]
            aux_slabs = aux_b.reshape((n_nested, per_slab, m_aux))
            bp_slabs = jnp.matmul(weighted_slab_conc[comp.label], aux_slabs)
            bp_cum = jnp.cumsum(bp_slabs, axis=0).reshape((n_nested * p, m_aux))
            bp_blocks.append(bp_cum)

        patch_cache.append(
            (patch, st_quad, sp_quad, st_quad.normals, frozendict(weighted_slab_conc))
        )

    b_mat = jnp.cumsum(b_slabs, axis=0).reshape((n_nested * p, m))
    b_prime = (
        jnp.concatenate(bp_blocks, axis=1)
        if bp_blocks
        else jnp.zeros((n_nested * p, 0), dtype=jnp.float64)
    )
    return b_mat, b_prime, tuple(patch_cache)


def _assemble_nested_volume_and_temporal(
    plan: SpaceTimeWindowPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Build block-lower-triangular volume weights and block-diagonal horizon weights."""
    n_nested = plan.num_nested_windows
    q_t = plan.time_quadrature_order
    p = plan.test_basis.rank
    n_x = plan.spatial_volume_quadrature.coords.shape[0]
    per_slab = q_t * n_x
    d_space = plan.green_identity.spatial_dim

    phi_vol = _evaluate_basis_batch(plan.test_basis, plan.volume_quadrature.coords)
    vol_w_slabs = (plan.volume_quadrature.weights[:, None] * phi_vol).reshape(
        (n_nested, per_slab, p)
    )
    vol_w_slabs = jnp.swapaxes(vol_w_slabs, 1, 2)  # (L, p, per_slab)
    lower_mask = jnp.tril(jnp.ones((n_nested, n_nested), dtype=jnp.float64))
    # Broadcast (L, L, 1, 1) * (1, L, p, per_slab) -> transpose to (L, p, L, per_slab).
    vol_blocks = lower_mask[:, :, None, None] * vol_w_slabs[None, :, :, :]
    vol_test_weights = jnp.transpose(vol_blocks, (0, 2, 1, 3)).reshape(
        (n_nested * p, n_nested * per_slab)
    )

    sp_coords = plan.spatial_volume_quadrature.coords
    sp_weights = plan.spatial_volume_quadrature.weights
    end_coord_blocks: list[Array] = []
    end_w_blocks: list[Array] = []
    for tau in plan.window_ends:
        t_col = jnp.full((n_x, 1), tau, dtype=jnp.float64)
        ec = jnp.concatenate((sp_coords, t_col), axis=-1)
        phi_e = _evaluate_basis_batch(plan.test_basis, ec)
        end_coord_blocks.append(ec)
        end_w_blocks.append((sp_weights[:, None] * phi_e).T)

    end_coords = jnp.concatenate(end_coord_blocks, axis=0)
    diag_mask = jnp.eye(n_nested, dtype=jnp.float64)
    end_stack = jnp.stack(end_w_blocks, axis=0)  # (L, p, n_x)
    end_blocks = diag_mask[:, :, None, None] * end_stack[:, None, :, :]
    end_test_weights = jnp.transpose(end_blocks, (0, 2, 1, 3)).reshape(
        (n_nested * p, n_nested * n_x)
    )
    j_end = end_test_weights @ plan.lift.basis(end_coords).astype(jnp.float64)

    t0_col = jnp.full((n_x, 1), plan.t_start, dtype=jnp.float64)
    init_coords = jnp.concatenate((sp_coords, t0_col), axis=-1)
    phi_init = _evaluate_basis_batch(plan.test_basis, init_coords)
    init_test_weights = (sp_weights[:, None] * phi_init).T  # (p, n_x)
    l_init = plan.lift.basis(init_coords).astype(jnp.float64)
    if l_init.shape[1] > 0:
        init_contrib = jnp.tile(init_test_weights @ l_init, (n_nested, 1))
        j_end = j_end - init_contrib

    if init_coords.shape[1] != d_space + 1:
        raise RuntimeError("Internal invariant failed: init_coords dimension mismatch.")
    return (
        vol_test_weights,
        end_coords,
        end_test_weights,
        j_end,
        init_coords,
        init_test_weights,
    )


def _assemble_nested_flux_operators(
    plan: SpaceTimeWindowPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Assemble block-lower-triangular conservative flux IBP weights across nested slabs."""
    n_nested = plan.num_nested_windows
    q_t = plan.time_quadrature_order
    p = plan.test_basis.rank
    d_space = plan.green_identity.spatial_dim
    n_x = plan.spatial_volume_quadrature.coords.shape[0]
    per_slab_v = q_t * n_x

    vol_coords = plan.volume_quadrature.coords
    vol_weights = plan.volume_quadrature.weights
    zero_normals = jnp.zeros((vol_coords.shape[0], d_space), dtype=jnp.float64)
    vol_grad = evaluate_trefftz_traces(
        plan.test_basis, vol_coords, zero_normals, ("grad_u",)
    )["grad_u"].astype(jnp.float64)
    # Shape (L, per_slab_v, D_x, p)
    fg_slabs = (vol_weights[:, None, None] * vol_grad[:, :d_space, :]).reshape(
        (n_nested, per_slab_v, d_space, p)
    )
    # Slab r contributes to horizons ell >= r (upper-triangular mask[r, ell]).
    upper_mask = jnp.triu(jnp.ones((n_nested, n_nested), dtype=jnp.float64))
    fg_blocks = upper_mask[:, None, None, :, None] * fg_slabs[:, :, :, None, :]
    flux_vol_grad = fg_blocks.reshape((n_nested * per_slab_v, d_space, n_nested * p))

    fb_coords_list: list[Array] = []
    fb_normals_list: list[Array] = []
    fb_weights_list: list[Array] = []
    fb_phi_list: list[Array] = []
    for patch in plan.partition.patch_order:
        st_q = plan.boundary_quadrature[patch]
        n_b = plan.spatial_boundary_quadrature[patch].coords.shape[0]
        per_slab_b = q_t * n_b
        phi_b = evaluate_trefftz_traces(
            plan.test_basis, st_q.coords, st_q.normals, ("u",)
        )["u"].astype(jnp.float64)
        phi_slabs = phi_b.reshape((n_nested, per_slab_b, p))
        phi_blocks = upper_mask[:, None, :, None] * phi_slabs[:, :, None, :]
        fb_coords_list.append(st_q.coords)
        fb_normals_list.append(st_q.normals)
        fb_weights_list.append(st_q.weights)
        fb_phi_list.append(phi_blocks.reshape((n_nested * per_slab_b, n_nested * p)))

    return (
        flux_vol_grad,
        jnp.concatenate(fb_coords_list, axis=0),
        jnp.concatenate(fb_normals_list, axis=0),
        jnp.concatenate(fb_weights_list, axis=0),
        jnp.concatenate(fb_phi_list, axis=0),
    )


def _extract_particular_patch_traces(
    plan: SpaceTimeWindowPlan,
    sp_quad: BoundaryPatchQuadrature,
    time_nodes: Array,
    boundary_data: Mapping[str, Any],
    /,
) -> frozendict[str, Array]:
    spatial_id = plan.green_identity.spatial_identity
    lift = plan.lift
    b_coords = sp_quad.coords
    b_normals = sp_quad.normals

    def _at_time(t_scalar: Array) -> frozendict[str, Array]:
        def _slice(x_vec: Array) -> Array:
            return lift.particular(
                jnp.concatenate((x_vec, t_scalar[None]), axis=0), boundary_data
            )

        return spatial_id.extract_cauchy_traces(_slice, b_coords, b_normals)

    return jax.vmap(_at_time)(time_nodes)


def _extract_particular_component_trace(
    plan: SpaceTimeWindowPlan,
    st_quad: BoundaryPatchQuadrature,
    sp_quad: BoundaryPatchQuadrature,
    all_time_nodes: Array,
    component: TraceComponent,
    boundary_data: Mapping[str, Any],
    /,
) -> Array:
    lift = plan.lift
    if component.kind == "dirichlet" or (
        component.kind == "derivative" and component.order == 0
    ):
        return lift.particular(st_quad.coords, boundary_data).astype(jnp.float64)
    if component.kind == "neumann" or (
        component.kind == "derivative" and component.order == 1
    ):
        n_pts = st_quad.coords.shape[0]
        if component.kind == "derivative" and plan.green_identity.spatial_dim == 1:
            dir_x = jnp.ones((n_pts, 1), dtype=jnp.float64)
        else:
            dir_x = st_quad.normals.astype(jnp.float64)
        tangent = jnp.concatenate(
            (dir_x, jnp.zeros((n_pts, 1), dtype=jnp.float64)), axis=-1
        )
        _, deriv = jax.jvp(
            lambda c: lift.particular(c, boundary_data).astype(jnp.float64),
            (st_quad.coords,),
            (tangent,),
        )
        return deriv.astype(jnp.float64)
    traces = _extract_particular_patch_traces(
        plan, sp_quad, all_time_nodes, boundary_data
    )
    return jnp.asarray(traces[component.label], dtype=jnp.float64).reshape((-1,))


def _build_nested_rhs_evaluator(
    plan: SpaceTimeWindowPlan,
    patch_cache: tuple[
        tuple[
            str,
            BoundaryPatchQuadrature,
            BoundaryPatchQuadrature,
            Array,
            frozendict[str, Array],
        ],
        ...,
    ],
    end_coords: Array,
    end_test_weights: Array,
    init_coords: Array,
    init_test_weights: Array,
    /,
) -> Callable[[Mapping[str, Any]], Array]:
    n_nested = plan.num_nested_windows
    q_t = plan.time_quadrature_order
    p = plan.test_basis.rank
    d_space = plan.green_identity.spatial_dim
    all_time_nodes = jnp.concatenate(plan.subwindow_time_nodes, axis=0)

    def _rhs_evaluator(boundary_data: Mapping[str, Any], /) -> Array:
        rhs_slabs = jnp.zeros((n_nested, p), dtype=jnp.float64)
        for patch, st_quad, sp_quad, spatial_normals, weighted_slab_conc in patch_cache:
            per_slab = q_t * sp_quad.coords.shape[0]
            for comp in plan.partition.prescribed[patch]:
                found, spec = _lookup_prescribed_spec(boundary_data, patch, comp.label)
                if found:
                    vals = _eval_prescribed_spec(
                        spec, st_quad.coords, spatial_normals
                    ).reshape((n_nested, per_slab))
                else:
                    vals = _extract_particular_component_trace(
                        plan, st_quad, sp_quad, all_time_nodes, comp, boundary_data
                    ).reshape((n_nested, per_slab))
                rhs_slabs = rhs_slabs - ein.contract(
                    "lpq,lq->lp", weighted_slab_conc[comp.label], vals
                )

            for comp in plan.partition.unknown_encoded[patch]:
                vals = _extract_particular_component_trace(
                    plan, st_quad, sp_quad, all_time_nodes, comp, boundary_data
                ).reshape((n_nested, per_slab))
                rhs_slabs = rhs_slabs - ein.contract(
                    "lpq,lq->lp", weighted_slab_conc[comp.label], vals
                )

        rhs = jnp.cumsum(rhs_slabs, axis=0).reshape((n_nested * p,))
        l0_end = plan.lift.particular(end_coords, boundary_data).astype(jnp.float64)
        rhs = rhs - end_test_weights @ l0_end

        if "initial_fn" in boundary_data and boundary_data["initial_fn"] is not None:
            spatial_init = init_coords[:, :d_space]
            u0_vals = _eval_prescribed_spec(
                boundary_data["initial_fn"],
                spatial_init,
                jnp.zeros_like(spatial_init),
            )
        else:
            u0_vals = plan.lift.particular(init_coords, boundary_data).astype(jnp.float64)
        init_term = init_test_weights @ u0_vals
        return rhs + jnp.tile(init_term, (n_nested,))

    return _rhs_evaluator


@checked
def prepare_spacetime_global_relation(
    plan: SpaceTimeWindowPlan,
    /,
) -> PreparedGlobalRelation:
    """Assemble and certify a ``PreparedGlobalRelation`` over all nested horizons ``tau_l``."""
    if plan.num_nested_windows == 1:
        return prepare_global_relation(plan.as_single_horizon_plan())

    _verify_spacetime_gate_preservation(plan)
    b_mat, b_prime, patch_cache = _assemble_nested_patch_operators(plan)
    (
        vol_test_weights,
        end_coords,
        end_test_weights,
        j_end,
        init_coords,
        init_test_weights,
    ) = _assemble_nested_volume_and_temporal(plan)

    flux_vol_grad: Array | None = None
    fb_coords: Array | None = None
    fb_normals: Array | None = None
    fb_weights: Array | None = None
    fb_phi: Array | None = None
    if _has_conservative_flux(plan.green_identity):
        flux_vol_grad, fb_coords, fb_normals, fb_weights, fb_phi = (
            _assemble_nested_flux_operators(plan)
        )

    rhs_eval = _build_nested_rhs_evaluator(
        plan,
        patch_cache,
        end_coords,
        end_test_weights,
        init_coords,
        init_test_weights,
    )
    return PreparedGlobalRelation.from_assembled_operators(
        B=b_mat,
        B_prime=b_prime,
        volume_coords=plan.volume_quadrature.coords,
        volume_test_weights=vol_test_weights,
        lift=plan.lift,
        rhs_evaluator=rhs_eval,
        J_end=j_end,
        rule=plan.rule,
        is_linear=plan.is_linear,
        annihilator_rcond=plan.annihilator_rcond,
        max_unknowns=plan.max_unknowns,
        max_tests=plan.max_tests,
        plan_id=plan.plan_id,
        end_coords=end_coords,
        end_test_weights=end_test_weights,
        green_identity=plan.green_identity if flux_vol_grad is not None else None,
        flux_volume_grad_weights=flux_vol_grad,
        flux_boundary_coords=fb_coords,
        flux_boundary_normals=fb_normals,
        flux_boundary_weights=fb_weights,
        flux_boundary_phi=fb_phi,
    )


# ---------------------------------------------------------------------------
# Frozen Terminal Handoff & Enforcement Construction Helpers
# ---------------------------------------------------------------------------


def _stop_gradient_tree(tree: Any, /) -> Any:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


@final
class _TimeSliceEvaluator(StrictModule, ExplicitFreeze):
    """Frozen spatial evaluator binding ``t = time_value`` on a completed space-time field."""

    field: DomainFunction
    time_value: Array
    spatial_dim: int = eqx.field(static=True)
    space_is_scalar: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        field: DomainFunction,
        time_value: ArrayLike,
        *,
        spatial_dim: int,
        space_is_scalar: bool,
    ) -> None:
        self.field = _stop_gradient_tree(field)
        self.time_value = jax.lax.stop_gradient(
            jnp.asarray(time_value, dtype=jnp.float64).reshape(())
        )
        self.spatial_dim = positive_integer(spatial_dim, "spatial_dim")
        if not isinstance(space_is_scalar, bool):
            raise TypeError("space_is_scalar must be boolean.")
        self.space_is_scalar = space_is_scalar

    def __call__(
        self,
        *args: Any,
        key: PRNGKey | None = None,
        **kwargs: Any,
    ) -> Array:
        raw = self.field.func(*args, self.time_value, key=key, **kwargs)
        return jnp.asarray(raw, dtype=jnp.float64)


@final
class _TerminalInitialCondition(StrictModule, ExplicitFreeze):
    """Batched & AD-safe ``u_0(x)`` wrapper over a completed terminal ``DomainFunction``."""

    terminal_field: DomainFunction
    spatial_dim: int = eqx.field(static=True)
    space_is_scalar: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        terminal_field: DomainFunction,
        *,
        spatial_dim: int,
    ) -> None:
        if len(terminal_field.deps) != 1:
            raise ValueError(
                f"Terminal field must depend on one spatial label; got deps={terminal_field.deps!r}."
            )
        space_label = terminal_field.deps[0]
        space_factor = terminal_field.domain.factor(space_label)
        self.terminal_field = _stop_gradient_tree(terminal_field)
        self.spatial_dim = positive_integer(spatial_dim, "spatial_dim")
        self.space_is_scalar = isinstance(space_factor, AbstractScalarDomain)

    def _eval_one(self, point: Array, /) -> Array:
        arg = point[0] if self.space_is_scalar and self.spatial_dim == 1 else point
        return jnp.asarray(self.terminal_field.func(arg), dtype=jnp.float64).reshape(())

    def __call__(self, x: ArrayLike, /) -> Array:
        x_arr = jnp.asarray(x, dtype=jnp.float64)
        if x_arr.ndim == 0 and self.spatial_dim == 1:
            return self._eval_one(x_arr.reshape((1,)))
        if x_arr.ndim == 1:
            if x_arr.shape[0] != self.spatial_dim:
                raise ValueError(
                    f"Initial condition expected point dim {self.spatial_dim}; "
                    f"got shape {x_arr.shape}."
                )
            return self._eval_one(x_arr)
        if x_arr.shape[-1] != self.spatial_dim:
            raise ValueError(
                f"Initial condition expected trailing dim {self.spatial_dim}; "
                f"got shape {x_arr.shape}."
            )
        point_shape = x_arr.shape[:-1]
        flat = x_arr.reshape((-1, self.spatial_dim))
        return jax.vmap(self._eval_one)(flat).reshape(point_shape)


@final
class _InitialConditionAdapter(StrictModule):
    """Shape-normalizing wrapper over user-provided ``u_0(x)`` for window 0."""

    fn: Callable[[Array], Array]
    spatial_dim: int | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        fn: Callable[[Array], Array],
        *,
        spatial_dim: int | None = None,
    ) -> None:
        self.fn = fn
        self.spatial_dim = (
            None if spatial_dim is None else positive_integer(spatial_dim, "spatial_dim")
        )

    def _eval_one(self, point: Array, /) -> Array:
        return jnp.asarray(self.fn(point), dtype=jnp.float64).reshape(())

    def __call__(self, x: ArrayLike, /) -> Array:
        x_arr = jnp.asarray(x, dtype=jnp.float64)
        if x_arr.ndim == 0:
            if self.spatial_dim is not None and self.spatial_dim != 1:
                raise ValueError(
                    f"Initial condition expected point dim {self.spatial_dim}; "
                    f"got scalar shape {x_arr.shape}."
                )
            return self._eval_one(x_arr.reshape((1,)))
        if x_arr.ndim == 1:
            if self.spatial_dim is not None and x_arr.shape[0] != self.spatial_dim:
                raise ValueError(
                    f"Initial condition expected point dim {self.spatial_dim}; "
                    f"got shape {x_arr.shape}."
                )
            return self._eval_one(x_arr)
        d_space = x_arr.shape[-1] if self.spatial_dim is None else self.spatial_dim
        if x_arr.shape[-1] != d_space:
            raise ValueError(
                f"Initial condition expected trailing dim {d_space}; "
                f"got shape {x_arr.shape}."
            )
        point_shape = x_arr.shape[:-1]
        flat = x_arr.reshape((-1, d_space))
        return jax.vmap(self._eval_one)(flat).reshape(point_shape)


def _make_field_identity_condition(
    field: DomainFunction,
    field_name: str,
    condition_id: str,
    /,
) -> Condition:
    support = field.domain.component()
    codomain = FieldCodomain(support)
    spec = ProductFieldSpec((FieldSpec(field_name, codomain),))

    def _identity_op(
        values: Mapping[str, Any],
        *,
        key: PRNGKey | None = None,
        **kwargs: Any,
    ) -> DomainFunction:
        del key, kwargs
        return values[field_name]

    return Condition(
        condition_id,
        spec,
        CallableConditionOperator(_identity_op),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )


@checked
def build_global_relation_enforcement(
    functions: Mapping[str, DomainFunction],
    completion: GlobalRelationCompletion,
    *,
    condition_id: str | None = None,
) -> tuple[Condition, EnforcementProgram]:
    """Build the typed ``Condition`` and ``EnforcementProgram`` for one completion."""
    if not isinstance(functions, Mapping):
        raise TypeError("functions must be a mapping from field names to DomainFunction.")
    field_name = completion.source_field
    if field_name not in functions:
        raise KeyError(
            f"functions is missing GlobalRelationCompletion source field {field_name!r}."
        )
    base_field = functions[field_name]
    if not isinstance(base_field, DomainFunction):
        raise TypeError(
            f"functions[{field_name!r}] must be a DomainFunction; "
            f"got {type(base_field).__name__}."
        )
    resolved_cid = (
        canonical_identifier(condition_id, "condition_id")
        if condition_id is not None
        else f"gr-{field_name}-{completion.prepared_relation.prepared_id[:16]}"
    )
    condition = _make_field_identity_condition(base_field, field_name, resolved_cid)
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(condition, realization=completion),),
    )
    return condition, program


# ---------------------------------------------------------------------------
# Per-Window Problem & Causal Global Relation Window Adapter
# ---------------------------------------------------------------------------


def _resolve_solver_completion(
    solver: FunctionalSolver,
    field_name: str,
    /,
) -> tuple[Condition, GlobalRelationCompletion]:
    enforcement = solver.enforcement
    if enforcement is None:
        raise ValueError(
            f"FunctionalSolver has no EnforcementProgram for field {field_name!r}."
        )
    matches: list[tuple[Condition, GlobalRelationCompletion]] = []
    for spec in enforcement.realization_specs:
        realization = spec.realization
        if (
            isinstance(realization, GlobalRelationCompletion)
            and realization.source_field == field_name
        ):
            if not isinstance(spec.condition, Condition):
                raise RuntimeError(
                    "EnforcementSpec carrying GlobalRelationCompletion lost its Condition."
                )
            matches.append((spec.condition, realization))
    if not matches:
        raise ValueError(
            f"FunctionalSolver enforcement has no GlobalRelationCompletion for field {field_name!r}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"FunctionalSolver enforcement has multiple GlobalRelationCompletion specs "
            f"for field {field_name!r}."
        )
    return matches[0]


def _realize_completed_window_field(
    solver: FunctionalSolver,
    field_name: str,
    window_index: int,
    /,
) -> tuple[DomainFunction, GlobalRelationCompletion, GlobalRelationEvidence]:
    condition, completion = _resolve_solver_completion(solver, field_name)
    enforcement = solver.enforcement
    if enforcement is None:
        raise ValueError(
            f"FunctionalSolver has no EnforcementProgram for field {field_name!r}."
        )
    enf_state = (
        None if solver.training_state is None else solver.training_state.enforcement_state
    )
    accepted_step = 0 if enf_state is None else enf_state.accepted_step
    with derivative_runtime_context():
        prepared = enforcement.prepare_step(
            solver.functions,
            state=enf_state,
            accepted_step=accepted_step,
            attempt=0,
        )
    if not prepared.successful or prepared.fields is None:
        raise RuntimeError(
            f"Global Relation completion failed on window {window_index}: "
            f"{prepared.message}"
        )
    result = prepared.results.get(condition.condition_id)
    if result is None or not isinstance(result.evidence, GlobalRelationEvidence):
        raise RuntimeError(
            f"Global Relation completion on window {window_index} produced no "
            f"GlobalRelationEvidence for condition {condition.condition_id!r}."
        )
    completed = prepared.fields[field_name]
    if not isinstance(completed, DomainFunction):
        raise TypeError("Completed window field must be a DomainFunction.")
    return completed, completion, result.evidence


def _slice_completed_field_at_time(
    completed: DomainFunction,
    time_value: ArrayLike,
    spatial_dim: int,
    /,
) -> DomainFunction:
    if len(completed.deps) != 2:
        raise ValueError(
            f"Space-time completed field must have 2 dependencies (space, time); "
            f"got deps={completed.deps!r}."
        )
    space_label = completed.deps[0]
    spatial_domain = completed.domain.restrict((space_label,))
    space_factor = spatial_domain.factor(space_label)
    evaluator = _TimeSliceEvaluator(
        completed,
        time_value,
        spatial_dim=spatial_dim,
        space_is_scalar=isinstance(space_factor, AbstractScalarDomain),
    )
    return DomainFunction(
        domain=spatial_domain,
        deps=(space_label,),
        func=evaluator,
    )


def _evaluate_spatial_domain_function(
    field: DomainFunction,
    coords: Array,
    /,
) -> Array:
    if len(field.deps) != 1:
        raise ValueError(
            f"Terminal DomainFunction must have 1 spatial dependency; got {field.deps!r}."
        )
    space_label = field.deps[0]
    space_factor = field.domain.factor(space_label)
    d_space = coords.shape[1]
    is_scalar = isinstance(space_factor, AbstractScalarDomain) and d_space == 1

    def _eval_one(pt: Array) -> Array:
        arg = pt[0] if is_scalar else pt
        return jnp.asarray(field.func(arg), dtype=jnp.float64).reshape(())

    return jax.vmap(_eval_one)(coords)


def _evaluate_spacetime_domain_function_at_time(
    field: DomainFunction,
    spatial_coords: Array,
    time_value: Array,
    /,
) -> Array:
    if len(field.deps) != 2:
        raise ValueError(
            f"Space-time DomainFunction must have 2 dependencies; got {field.deps!r}."
        )
    space_label = field.deps[0]
    space_factor = field.domain.factor(space_label)
    d_space = spatial_coords.shape[1]
    is_scalar = isinstance(space_factor, AbstractScalarDomain) and d_space == 1
    t_scalar = jnp.asarray(time_value, dtype=jnp.float64).reshape(())

    def _eval_one(pt: Array) -> Array:
        arg = pt[0] if is_scalar else pt
        return jnp.asarray(field.func(arg, t_scalar), dtype=jnp.float64).reshape(())

    return jax.vmap(_eval_one)(spatial_coords)


def _congruent_tree(left: Any, right: Any, /) -> bool:
    return jax.tree.structure(left) == jax.tree.structure(right) and all(
        (tuple(a.shape), a.dtype) == (tuple(b.shape), b.dtype)
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True)
        if eqx.is_array(a) and eqx.is_array(b)
    )


def _transfer_solver_parameters(
    source_solver: FunctionalSolver,
    target_solver: FunctionalSolver,
    /,
) -> FunctionalSolver:
    updated: dict[str, DomainFunction] = dict(target_solver.functions)
    changed = False
    for name, target_fn in target_solver.functions.items():
        if name not in source_solver.functions:
            continue
        source_fn = source_solver.functions[name]
        src_params, src_state, _ = partition_parameters(source_fn)
        tgt_params, tgt_state, tgt_fixed = partition_parameters(target_fn)
        if not _congruent_tree(src_params, tgt_params):
            continue
        use_state = src_state if _congruent_tree(src_state, tgt_state) else tgt_state
        updated[name] = combine_parameters(src_params, use_state, tgt_fixed)
        changed = True
    if not changed:
        return target_solver
    return eqx.tree_at(lambda s: s.functions, target_solver, frozendict(updated))


def _unique_first_spatial_block(spacetime_coords: Array, /) -> Array:
    """Slice the first time-slice spatial block (or deduplicate if unordered)."""
    coords_np = np.asarray(jax.device_get(spacetime_coords), dtype=np.float64)
    if coords_np.ndim != 2 or coords_np.shape[0] < 1 or coords_np.shape[1] < 2:
        raise ValueError(
            f"spacetime_coords must have shape (N >= 1, D >= 2); got {coords_np.shape}."
        )
    if not np.all(np.isfinite(coords_np)):
        raise ValueError("spacetime_coords must contain only finite entries.")
    if coords_np.shape[0] <= 1:
        return jnp.asarray(coords_np[:, :-1], dtype=jnp.float64)
    t_col = coords_np[:, -1]
    t_first = t_col[0]
    first_block_len = 0
    for val in t_col:
        if val != t_first:
            break
        first_block_len += 1
    if (
        first_block_len > 0
        and first_block_len < coords_np.shape[0]
        and coords_np.shape[0] % first_block_len == 0
    ):
        first_spatial = coords_np[:first_block_len, :-1]
        num_blocks = coords_np.shape[0] // first_block_len
        blocks = coords_np[:, :-1].reshape((num_blocks, first_block_len, -1))
        if np.all(blocks == first_spatial[None, :, :]):
            return jnp.asarray(first_spatial, dtype=jnp.float64)
    _, unique_idx = np.unique(coords_np[:, :-1], axis=0, return_index=True)
    return jnp.asarray(coords_np[np.sort(unique_idx), :-1], dtype=jnp.float64)


def _default_probe_coords_from_completion(
    completion: GlobalRelationCompletion,
    /,
) -> Array:
    prepared = completion.prepared_relation
    source_coords = (
        prepared.end_coords if prepared.end_coords is not None else prepared.volume_coords
    )
    return _unique_first_spatial_block(source_coords)


def _spatial_dim_of_completion(completion: GlobalRelationCompletion, /) -> int:
    lift = completion.prepared_relation.lift
    if isinstance(lift, SpaceTimeIncrementalLift):
        return lift.space_dim
    if lift.spatial_dim < 2:
        raise ValueError(
            f"Space-time GlobalRelationCompletion lift must have spatial_dim >= 2; "
            f"got {lift.spatial_dim}."
        )
    return lift.spatial_dim - 1


@final
class GlobalRelationWindowProblem(StrictModule):
    """Per-window assembled components for space-time Global Relation training."""

    __strict_contract__ = True

    solver: FunctionalSolver
    completion: GlobalRelationCompletion
    condition: Condition
    seam_probe_coords: Float64[SeamProbeDim, SpatialCoordDim]
    spatial_coords_dim: Size[SpatialCoordDim] = eqx.field(static=True)
    field_name: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        solver: FunctionalSolver,
        completion: GlobalRelationCompletion,
        seam_probe_coords: ConvertibleToArray,
        condition: Condition | None = None,
    ) -> None:
        field_name = completion.source_field
        if field_name not in solver.functions:
            raise ValueError(
                f"solver.functions is missing completion source_field {field_name!r}."
            )
        resolved_cond, resolved_comp = _resolve_solver_completion(solver, field_name)
        if resolved_comp is not completion:
            raise ValueError(
                "completion must match the GlobalRelationCompletion registered in "
                "solver.enforcement."
            )
        if condition is not None and condition.condition_id != resolved_cond.condition_id:
            raise ValueError(
                f"condition_id {condition.condition_id!r} does not match solver enforcement "
                f"condition_id {resolved_cond.condition_id!r}."
            )
        expected_dim = _spatial_dim_of_completion(completion)
        probe_host = real_number_array(seam_probe_coords, "seam_probe_coords")
        if not np.all(np.isfinite(probe_host)):
            raise ValueError("seam_probe_coords must contain only finite entries.")
        scope = Scope()
        probe_arr = as_array(
            probe_host,
            Float64[SeamProbeDim, SpatialCoordDim],
            "seam_probe_coords",
            scope=scope,
        )
        if probe_arr.shape[1] != expected_dim:
            raise ValueError(
                f"seam_probe_coords trailing dim ({probe_arr.shape[1]}) must equal "
                f"spatial dimension {expected_dim}."
            )
        self.solver = solver
        self.completion = completion
        self.condition = resolved_cond
        self.seam_probe_coords = probe_arr
        self.spatial_coords_dim = expected_dim
        self.field_name = field_name


@final
class GlobalRelationWindowAdapter(FunctionalWindowAdapter):
    """Causal window adapter bridging ``FunctionalTimeWindowPlan`` with Global Relations."""

    field_name: str = eqx.field(static=True)
    initial_condition: Callable[[Array], Array]
    window_builder: WindowBuilderFn = eqx.field(static=True)
    seam_probe_coords: Array | None
    transfer_parameters: bool = eqx.field(static=True)
    adapter_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        field_name: str = "u",
        initial_condition: Callable[[Array], Array],
        window_builder: WindowBuilderFn,
        seam_probe_coords: ConvertibleToArray | None = None,
        transfer_parameters: bool = True,
        adapter_id: str | None = None,
    ) -> None:
        resolved_field = canonical_identifier(field_name, "field_name")
        if not isinstance(transfer_parameters, bool):
            raise TypeError("transfer_parameters must be boolean.")
        probe_arr: Array | None = None
        if seam_probe_coords is not None:
            probe_host = real_number_array(seam_probe_coords, "seam_probe_coords")
            if not np.all(np.isfinite(probe_host)):
                raise ValueError("seam_probe_coords must contain only finite entries.")
            if probe_host.ndim != 2 or probe_host.shape[0] < 1 or probe_host.shape[1] < 1:
                raise ValueError(
                    "seam_probe_coords must have shape (N_probe >= 1, spatial_dim >= 1); "
                    f"got {probe_host.shape}."
                )
            probe_arr = jnp.asarray(probe_host, dtype=jnp.float64)

        resolved_id = (
            canonical_identifier(adapter_id, "adapter_id")
            if adapter_id is not None
            else canonical_fingerprint(
                {
                    "kind": "global-relation-window-adapter",
                    "field_name": resolved_field,
                    "transfer_parameters": transfer_parameters,
                    "seam_probe_coords": (
                        None if probe_arr is None else array_tree_fingerprint(probe_arr)
                    ),
                    "window_builder": _callable_identity(window_builder),
                    "initial_condition": _callable_identity(initial_condition),
                }
            )
        )
        self.field_name = resolved_field
        self.initial_condition = initial_condition
        self.window_builder = window_builder
        self.seam_probe_coords = probe_arr
        self.transfer_parameters = transfer_parameters
        self.adapter_id = resolved_id

    def _validate_bounds(self, bounds: tuple[Array, Array], /) -> tuple[float, float]:
        if len(bounds) != 2:
            raise ValueError("Window bounds must be a (t_start, t_end) pair.")
        t0 = finite_real_scalar(float(jax.device_get(bounds[0])), "bounds[0]")
        t1 = finite_real_scalar(float(jax.device_get(bounds[1])), "bounds[1]")
        if t1 <= t0:
            raise ValueError(
                f"Window bounds must satisfy t_start < t_end; got ({t0}, {t1})."
            )
        return t0, t1

    def _resolve_initial_fn(
        self,
        window_index: int,
        previous_terminal: Mapping[str, DomainFunction] | None,
        /,
    ) -> Callable[[Array], Array]:
        if window_index == 0 and previous_terminal is None:
            return _InitialConditionAdapter(
                self.initial_condition,
                spatial_dim=(
                    None
                    if self.seam_probe_coords is None
                    else self.seam_probe_coords.shape[1]
                ),
            )
        if previous_terminal is None:
            raise ValueError(
                f"Window {window_index} requires previous_terminal containing {self.field_name!r}."
            )
        if self.field_name not in previous_terminal:
            raise KeyError(
                f"previous_terminal is missing field {self.field_name!r} for window {window_index}."
            )
        prev_field = previous_terminal[self.field_name]
        if not isinstance(prev_field, DomainFunction):
            raise TypeError(
                f"previous_terminal[{self.field_name!r}] must be a DomainFunction; "
                f"got {type(prev_field).__name__}."
            )
        if self.seam_probe_coords is not None:
            d_space = self.seam_probe_coords.shape[1]
        elif isinstance(prev_field.func, _TimeSliceEvaluator):
            d_space = prev_field.func.spatial_dim
        else:
            coord_shape = prev_field.domain.coordinate(prev_field.deps[0]).event_shape
            d_space = 1 if not coord_shape else coord_shape[0]
        return _TerminalInitialCondition(prev_field, spatial_dim=d_space)

    def build_window(
        self,
        previous_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
        /,
    ) -> tuple[FunctionalSolver, Array]:
        idx = nonnegative_integer(window_index, "window_index")
        self._validate_bounds(bounds)
        u0_fn = self._resolve_initial_fn(idx, previous_terminal)
        problem = self.window_builder(idx, bounds, u0_fn, previous_terminal)
        if not isinstance(problem, GlobalRelationWindowProblem):
            raise TypeError(
                f"window_builder must return a GlobalRelationWindowProblem; "
                f"got {type(problem).__name__}."
            )
        if problem.field_name != self.field_name:
            raise ValueError(
                f"GlobalRelationWindowProblem field {problem.field_name!r} does not "
                f"match adapter field_name {self.field_name!r}."
            )
        if (
            self.seam_probe_coords is not None
            and self.seam_probe_coords.shape[1] != problem.spatial_coords_dim
        ):
            raise ValueError(
                f"Adapter seam_probe_coords dim ({self.seam_probe_coords.shape[1]}) "
                f"does not match problem spatial_coords_dim ({problem.spatial_coords_dim})."
            )
        solver = problem.solver
        if self.transfer_parameters and isinstance(previous_solver, FunctionalSolver):
            solver = _transfer_solver_parameters(previous_solver, solver)
        cleared = eqx.tree_at(
            lambda s: s.training_state,
            solver,
            None,
            is_leaf=lambda value: value is None,
        )
        return cleared, problem.seam_probe_coords

    def build_solver(
        self,
        previous_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        previous_terminal: Mapping[str, DomainFunction] | None,
        /,
    ) -> FunctionalSolver:
        return self.build_window(
            previous_solver, window_index, bounds, previous_terminal
        )[0]

    def terminal_fields(
        self,
        solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        /,
    ) -> frozendict[str, DomainFunction]:
        if not isinstance(solver, FunctionalSolver):
            raise TypeError(
                f"terminal_fields expects a FunctionalSolver; got {type(solver).__name__}."
            )
        idx = nonnegative_integer(window_index, "window_index")
        _, t1 = self._validate_bounds(bounds)
        completed, completion, _ = _realize_completed_window_field(
            solver, self.field_name, idx
        )
        d_space = _spatial_dim_of_completion(completion)
        terminal = _slice_completed_field_at_time(completed, t1, d_space)
        return frozendict({self.field_name: terminal})

    def seam_metrics_with_context(
        self,
        previous_terminal: Mapping[str, DomainFunction],
        current_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        window_context: Any,
        /,
    ) -> frozendict[str, Array]:
        if not isinstance(current_solver, FunctionalSolver):
            raise TypeError(
                f"seam_metrics expects a FunctionalSolver; got {type(current_solver).__name__}."
            )
        idx = nonnegative_integer(window_index, "window_index")
        t0, _ = self._validate_bounds(bounds)
        if self.field_name not in previous_terminal:
            raise KeyError(
                f"previous_terminal is missing field {self.field_name!r} at window {idx}."
            )
        prev_field = previous_terminal[self.field_name]
        if not isinstance(prev_field, DomainFunction):
            raise TypeError(
                f"previous_terminal[{self.field_name!r}] must be a DomainFunction; "
                f"got {type(prev_field).__name__}."
            )
        completed, completion, evidence = _realize_completed_window_field(
            current_solver, self.field_name, idx
        )
        if self.seam_probe_coords is not None:
            probe = self.seam_probe_coords
        elif isinstance(window_context, Array):
            probe = window_context
        else:
            probe = _default_probe_coords_from_completion(completion)
        u_prev = _evaluate_spatial_domain_function(prev_field, probe)
        u_curr = _evaluate_spacetime_domain_function_at_time(
            completed, probe, jnp.asarray(t0, dtype=jnp.float64)
        )
        diff = u_curr - u_prev
        metrics: dict[str, Array] = {
            "seam_max_error": jnp.max(jnp.abs(diff)).astype(jnp.float64).reshape(()),
            "seam_l2_error": jnp.sqrt(jnp.mean(diff * diff))
            .astype(jnp.float64)
            .reshape(()),
            "global_relation_residual": evidence.residual_norm.astype(
                jnp.float64
            ).reshape(()),
            "global_relation_stationarity": evidence.stationarity_norm.astype(
                jnp.float64
            ).reshape(()),
        }
        if completion.prepared_relation.rule == "projected":
            metrics["global_relation_contraction_rate"] = (
                evidence.contraction_rate.astype(jnp.float64).reshape(())
            )
        return frozendict(metrics)

    def seam_metrics(
        self,
        previous_terminal: Mapping[str, DomainFunction],
        current_solver: Any,
        window_index: int,
        bounds: tuple[Array, Array],
        /,
    ) -> frozendict[str, Array]:
        return self.seam_metrics_with_context(
            previous_terminal,
            current_solver,
            window_index,
            bounds,
            None,
        )


__all__ = [
    "GlobalRelationWindowAdapter",
    "GlobalRelationWindowProblem",
    "NestedWindowDim",
    "SeamProbeDim",
    "SpaceTimeWindowPlan",
    "SpatialCoordDim",
    "WindowBuilderFn",
    "build_global_relation_enforcement",
    "build_spacetime_window_plan",
    "prepare_spacetime_global_relation",
]
