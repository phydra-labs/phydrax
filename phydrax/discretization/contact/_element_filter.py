#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic element-level contact exclusion filters for deformable bodies.

Host preparation expands element-pair exclusion rules (including tet-tet -> VT,
tri-tri -> VT + EE, tet-tri -> VT, and body/all wildcard rules) into sorted
canonical ``int64`` packed feature-key pairs. Runtime queries execute a pure-JAX
``O(log K)`` branchless binary search with zero host synchronization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import IntEnum
from numbers import Integral
from typing import assert_never, final, get_args, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked, ConvertibleToArray, Dim, Int32, Int64, parse


type ElementFilterTargetKind = Literal["vertex", "triangle", "tetrahedron", "body", "all"]
type ElementFilterFeatureKind = Literal[
    "vertex", "edge", "triangle", "tetrahedron", "body", "all"
]

ANY_BODY_ID: int = (1 << 28) - 1
_MAX_BODY_ID: int = ANY_BODY_ID - 1
_MAX_ELEMENT_INDEX: int = (1 << 32) - 1
_BODY_SHIFT: int = 32
_KIND_SHIFT: int = 60
_ELEMENT_MASK: int = 0xFFFFFFFF
_BODY_MASK: int = 0x0FFFFFFF


class ElementFilterKeyKind(IntEnum):
    """Canonical 3-bit feature kind code stored in packed ``int64`` filter keys."""

    VERTEX = 0
    EDGE = 1
    TRIANGLE = 2
    TETRAHEDRON = 3
    BODY = 4
    ALL = 5


class RulePairDim(Dim, minimum=1):
    """Exclusion pairs declared by one rule."""


class FilterPairDim(Dim):
    """Sorted unique exclusion key pairs in a prepared filter."""


def _feature_kind_code(kind: ElementFilterFeatureKind, /) -> int:
    match kind:
        case "vertex":
            return int(ElementFilterKeyKind.VERTEX)
        case "edge":
            return int(ElementFilterKeyKind.EDGE)
        case "triangle":
            return int(ElementFilterKeyKind.TRIANGLE)
        case "tetrahedron":
            return int(ElementFilterKeyKind.TETRAHEDRON)
        case "body":
            return int(ElementFilterKeyKind.BODY)
        case "all":
            return int(ElementFilterKeyKind.ALL)
        case _ as unreachable:
            assert_never(unreachable)


def _feature_kind_from_code(code: int, /) -> ElementFilterFeatureKind:
    for candidate in get_args(ElementFilterFeatureKind.__value__):
        if _feature_kind_code(candidate) == code:
            return candidate
    raise ValueError(f"Unknown packed element filter kind code: {code}.")


def _validate_body_id(body_id: int, name: str, /, *, allow_any: bool = False) -> int:
    if isinstance(body_id, bool) or not isinstance(body_id, Integral):
        raise TypeError(f"{name} must be an integer.")
    value = int(body_id)
    upper = ANY_BODY_ID if allow_any else _MAX_BODY_ID
    if value < 0 or value > upper:
        raise ValueError(f"{name} must lie in [0, {upper}].")
    return value


def pack_element_filter_key(
    body_id: int,
    kind: ElementFilterFeatureKind,
    element_index: int = 0,
    /,
) -> int:
    """Pack ``(body_id, kind, element_index)`` into a nonnegative ``int64`` key."""
    parsed_kind = parse(kind, ElementFilterFeatureKind, "kind")
    body = _validate_body_id(body_id, "body_id", allow_any=(parsed_kind == "all"))
    if isinstance(element_index, bool) or not isinstance(element_index, Integral):
        raise TypeError("element_index must be an integer.")
    elem = int(element_index)
    if elem < 0 or elem > _MAX_ELEMENT_INDEX:
        raise ValueError(f"element_index must lie in [0, {_MAX_ELEMENT_INDEX}].")
    if parsed_kind in ("body", "all"):
        elem = 0
    code = _feature_kind_code(parsed_kind)
    return (code << _KIND_SHIFT) | (body << _BODY_SHIFT) | elem


def unpack_element_filter_key(key: int, /) -> tuple[int, ElementFilterFeatureKind, int]:
    """Decode one packed ``int64`` filter key into ``(body_id, kind, element_index)``."""
    if isinstance(key, bool) or not isinstance(key, Integral):
        raise TypeError("key must be an integer.")
    raw = int(key)
    if raw < 0:
        raise ValueError("Packed element filter key must be nonnegative.")
    code = (raw >> _KIND_SHIFT) & 0x7
    body = (raw >> _BODY_SHIFT) & _BODY_MASK
    elem = raw & _ELEMENT_MASK
    return body, _feature_kind_from_code(code), elem


def pack_element_filter_keys(
    body_ids: ArrayLike,
    kind: ElementFilterFeatureKind,
    element_indices: ArrayLike = 0,
    /,
) -> Array:
    """Vectorized pure-JAX packing of feature identities into ``int64`` keys."""
    parsed_kind = parse(kind, ElementFilterFeatureKind, "kind")
    bodies = jnp.asarray(body_ids, dtype=jnp.int64)
    elems = jnp.asarray(element_indices, dtype=jnp.int64)
    upper_body = ANY_BODY_ID if parsed_kind == "all" else _MAX_BODY_ID
    if not isinstance(bodies, Tracer):
        bodies_host = np.asarray(bodies, dtype=np.int64)
        if np.any(bodies_host < 0) or np.any(bodies_host > upper_body):
            raise ValueError(f"body_ids must lie in [0, {upper_body}].")
    if parsed_kind not in ("body", "all") and not isinstance(elems, Tracer):
        elems_host = np.asarray(elems, dtype=np.int64)
        if np.any(elems_host < 0) or np.any(elems_host > _MAX_ELEMENT_INDEX):
            raise ValueError(f"element_indices must lie in [0, {_MAX_ELEMENT_INDEX}].")
    bodies, elems = jnp.broadcast_arrays(bodies, elems)
    if parsed_kind in ("body", "all"):
        elems = jnp.zeros_like(elems)
    code = jnp.asarray(_feature_kind_code(parsed_kind), dtype=jnp.int64)
    kind_shift = jnp.asarray(_KIND_SHIFT, dtype=jnp.int64)
    body_shift = jnp.asarray(_BODY_SHIFT, dtype=jnp.int64)
    body_bits = bodies & jnp.asarray(_BODY_MASK, dtype=jnp.int64)
    elem_bits = elems & jnp.asarray(_ELEMENT_MASK, dtype=jnp.int64)
    return (code << kind_shift) | (body_bits << body_shift) | elem_bits


def _normalize_rule_indices(
    indices: ConvertibleToArray | None,
    kind: ElementFilterTargetKind,
    name: str,
    /,
) -> np.ndarray | None:
    if kind in ("body", "all"):
        if indices is not None:
            raw = np.asarray(indices)
            if raw.size > 0:
                raise ValueError(f"{name} must be omitted when kind is {kind!r}.")
        return None
    if indices is None:
        raise ValueError(f"{name} is required when kind is {kind!r}.")
    raw = np.asarray(indices)
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"{name} must contain integer element indices.")
    if raw.ndim == 0:
        arr = np.asarray([int(raw.item())], dtype=np.int32)
    elif raw.ndim == 1 and raw.size > 0:
        arr = np.asarray(raw, dtype=np.int32)
    else:
        raise ValueError(f"{name} must be a scalar or nonempty 1-D integer array.")
    if np.any(arr < 0):
        raise ValueError(f"{name} must contain nonnegative element indices.")
    return arr


@final
class ElementExclusionRule(StrictModule, NonTrainableState):
    """One declarative exclusion rule between two deformable or rigid targets."""

    __strict_contract__ = True

    left_body_id: int = eqx.field(static=True)
    left_kind: ElementFilterTargetKind = eqx.field(static=True)
    right_body_id: int = eqx.field(static=True)
    right_kind: ElementFilterTargetKind = eqx.field(static=True)
    left_indices: Int32[RulePairDim]
    right_indices: Int32[RulePairDim]
    rule_id: str = eqx.field(static=True)

    def __init__(
        self,
        left_body_id: int,
        left_kind: ElementFilterTargetKind,
        right_body_id: int,
        right_kind: ElementFilterTargetKind,
        /,
        *,
        left_indices: ConvertibleToArray | None = None,
        right_indices: ConvertibleToArray | None = None,
    ) -> None:
        l_kind = parse(left_kind, ElementFilterTargetKind, "left_kind")
        r_kind = parse(right_kind, ElementFilterTargetKind, "right_kind")
        l_body = _validate_body_id(
            left_body_id, "left_body_id", allow_any=(l_kind == "all")
        )
        r_body = _validate_body_id(
            right_body_id, "right_body_id", allow_any=(r_kind == "all")
        )
        l_arr = _normalize_rule_indices(left_indices, l_kind, "left_indices")
        r_arr = _normalize_rule_indices(right_indices, r_kind, "right_indices")

        if l_arr is None and r_arr is None:
            l_norm = np.zeros((1,), dtype=np.int32)
            r_norm = np.zeros((1,), dtype=np.int32)
        elif l_arr is None and r_arr is not None:
            l_norm = np.zeros(r_arr.shape, dtype=np.int32)
            r_norm = r_arr
        elif l_arr is not None and r_arr is None:
            l_norm = l_arr
            r_norm = np.zeros(l_arr.shape, dtype=np.int32)
        else:
            if l_arr is None or r_arr is None:
                raise RuntimeError("Unreachable normalized index state.")
            if l_arr.shape == r_arr.shape:
                l_norm, r_norm = l_arr, r_arr
            elif l_arr.size == 1:
                l_norm = np.broadcast_to(l_arr, r_arr.shape).copy()
                r_norm = r_arr
            elif r_arr.size == 1:
                l_norm = l_arr
                r_norm = np.broadcast_to(r_arr, l_arr.shape).copy()
            else:
                raise ValueError(
                    "left_indices and right_indices must have matching lengths or length 1."
                )

        self.left_body_id = l_body
        self.left_kind = l_kind
        self.right_body_id = r_body
        self.right_kind = r_kind
        self.left_indices = jnp.asarray(l_norm, dtype=jnp.int32)
        self.right_indices = jnp.asarray(r_norm, dtype=jnp.int32)
        self.rule_id = canonical_fingerprint(
            {
                "kind": "element-exclusion-rule",
                "left_body_id": l_body,
                "left_kind": l_kind,
                "right_body_id": r_body,
                "right_kind": r_kind,
                "left_indices": array_tree_fingerprint(l_norm),
                "right_indices": array_tree_fingerprint(r_norm),
            }
        )


def _validate_mesh_mapping(
    meshes: Mapping[int, ArrayLike] | None,
    arity: int,
    name: str,
    /,
) -> tuple[tuple[int, np.ndarray], ...]:
    if meshes is None:
        return ()
    if not isinstance(meshes, Mapping):
        raise TypeError(f"{name} must be a mapping from body_id to topology array.")
    entries: list[tuple[int, np.ndarray]] = []
    for raw_body_id, raw_topo in sorted(meshes.items(), key=lambda item: int(item[0])):
        body_id = _validate_body_id(raw_body_id, f"{name} body_id")
        topo = np.asarray(raw_topo)
        if topo.ndim != 2 or topo.shape[1:] != (arity,) or topo.shape[0] < 1:
            raise ValueError(
                f"{name}[{body_id}] must have shape (element_count, {arity})."
            )
        if np.issubdtype(topo.dtype, np.bool_) or not np.issubdtype(
            topo.dtype, np.integer
        ):
            raise TypeError(f"{name}[{body_id}] must contain integer vertex indices.")
        cells = np.asarray(topo, dtype=np.int32)
        if np.any(cells < 0):
            raise ValueError(f"{name}[{body_id}] contains negative vertex indices.")
        if np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
            raise ValueError(
                f"{name}[{body_id}] cannot repeat vertices within an element."
            )
        entries.append((body_id, cells))
    return tuple(entries)


@final
class DeformableElementFilterPlan(StrictModule, NonTrainableState):
    """Host specification for deformable element-level collision exclusion filters."""

    rules: tuple[ElementExclusionRule, ...]
    tetrahedral_body_ids: tuple[int, ...] = eqx.field(static=True)
    tetrahedral_meshes: tuple[Array, ...]
    triangle_body_ids: tuple[int, ...] = eqx.field(static=True)
    triangle_meshes: tuple[Array, ...]
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        rules: Sequence[ElementExclusionRule],
        /,
        *,
        tetrahedral_meshes: Mapping[int, ArrayLike] | None = None,
        triangle_meshes: Mapping[int, ArrayLike] | None = None,
        plan_id: str | None = None,
    ) -> None:
        if isinstance(rules, (str, bytes)):
            raise TypeError("rules must be a sequence of ElementExclusionRule values.")
        rule_tuple = tuple(rules)
        if any(not isinstance(rule, ElementExclusionRule) for rule in rule_tuple):
            raise TypeError("Every rule must be an ElementExclusionRule.")
        tet_entries = _validate_mesh_mapping(tetrahedral_meshes, 4, "tetrahedral_meshes")
        tri_entries = _validate_mesh_mapping(triangle_meshes, 3, "triangle_meshes")
        tet_body_ids = tuple(body_id for body_id, _ in tet_entries)
        tri_body_ids = tuple(body_id for body_id, _ in tri_entries)
        tet_arrays = tuple(jnp.asarray(arr, dtype=jnp.int32) for _, arr in tet_entries)
        tri_arrays = tuple(jnp.asarray(arr, dtype=jnp.int32) for _, arr in tri_entries)

        generated = canonical_fingerprint(
            {
                "kind": "deformable-element-filter-plan",
                "rules": [rule.rule_id for rule in rule_tuple],
                "tetrahedral_meshes": [
                    (body_id, array_tree_fingerprint(arr)) for body_id, arr in tet_entries
                ],
                "triangle_meshes": [
                    (body_id, array_tree_fingerprint(arr)) for body_id, arr in tri_entries
                ],
            }
        )
        resolved = generated if plan_id is None else str(plan_id)
        if not resolved:
            raise ValueError("plan_id must be nonempty or None.")

        self.rules = rule_tuple
        self.tetrahedral_body_ids = tet_body_ids
        self.tetrahedral_meshes = tet_arrays
        self.triangle_body_ids = tri_body_ids
        self.triangle_meshes = tri_arrays
        self.plan_id = resolved

    def prepare(self) -> PreparedDeformableElementFilter:
        """Expand rules into deterministic sorted ``int64`` key pairs."""
        return PreparedDeformableElementFilter(self)


def _canonical_triangle_edges(
    triangles: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    """Build sorted unique undirected edges and per-triangle edge index mapping."""
    local = triangles[:, ((0, 1), (1, 2), (2, 0))]
    sorted_local = np.sort(local, axis=2)
    flat = sorted_local.reshape((-1, 2))
    unique_edges = np.unique(flat, axis=0).astype(np.int32, copy=False)
    edge_lookup: dict[tuple[int, int], int] = {
        (int(row[0]), int(row[1])): idx for idx, row in enumerate(unique_edges.tolist())
    }
    tri_edge_indices = np.empty((triangles.shape[0], 3), dtype=np.int32)
    for tri_idx in range(triangles.shape[0]):
        for local_e in range(3):
            a = int(sorted_local[tri_idx, local_e, 0])
            b = int(sorted_local[tri_idx, local_e, 1])
            tri_edge_indices[tri_idx, local_e] = edge_lookup[(a, b)]
    return unique_edges, tri_edge_indices, edge_lookup


def _side_expansion(
    body_id: int,
    kind: ElementFilterTargetKind,
    index: int,
    tet_map: dict[int, np.ndarray],
    tri_map: dict[int, np.ndarray],
    tri_edge_map: dict[int, np.ndarray],
    /,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Return ``(primary_key, vertex_keys, edge_keys)`` for one rule endpoint."""
    match kind:
        case "vertex":
            return pack_element_filter_key(body_id, "vertex", index), (), ()
        case "tetrahedron":
            if body_id not in tet_map:
                raise ValueError(
                    f"Tetrahedral mesh topology for body_id={body_id} is required "
                    "to expand tetrahedron exclusions."
                )
            tets = tet_map[body_id]
            if index < 0 or index >= tets.shape[0]:
                raise ValueError(
                    f"Tetrahedron index {index} out of range for body_id={body_id}."
                )
            primary = pack_element_filter_key(body_id, "tetrahedron", index)
            verts = tuple(
                pack_element_filter_key(body_id, "vertex", int(v))
                for v in tets[index].tolist()
            )
            return primary, verts, ()
        case "triangle":
            if body_id not in tri_map:
                raise ValueError(
                    f"Triangle mesh topology for body_id={body_id} is required "
                    "to expand triangle exclusions."
                )
            tris = tri_map[body_id]
            if index < 0 or index >= tris.shape[0]:
                raise ValueError(
                    f"Triangle index {index} out of range for body_id={body_id}."
                )
            primary = pack_element_filter_key(body_id, "triangle", index)
            verts = tuple(
                pack_element_filter_key(body_id, "vertex", int(v))
                for v in tris[index].tolist()
            )
            edges = tuple(
                pack_element_filter_key(body_id, "edge", int(e))
                for e in tri_edge_map[body_id][index].tolist()
            )
            return primary, verts, edges
        case "body":
            return pack_element_filter_key(body_id, "body", 0), (), ()
        case "all":
            return pack_element_filter_key(body_id, "all", 0), (), ()
        case _ as unreachable:
            assert_never(unreachable)


def _append_canonical_pair(
    pairs: list[tuple[int, int]], left: int, right: int, /
) -> None:
    if left <= right:
        pairs.append((left, right))
    else:
        pairs.append((right, left))


def _expand_single_rule_host(
    rule: ElementExclusionRule,
    tet_map: dict[int, np.ndarray],
    tri_map: dict[int, np.ndarray],
    tri_edge_map: dict[int, np.ndarray],
    raw_pairs: list[tuple[int, int]],
    /,
) -> None:
    l_indices = np.asarray(rule.left_indices, dtype=np.int32).tolist()
    r_indices = np.asarray(rule.right_indices, dtype=np.int32).tolist()
    for l_idx, r_idx in zip(l_indices, r_indices, strict=True):
        l_prim, l_verts, l_edges = _side_expansion(
            rule.left_body_id,
            rule.left_kind,
            int(l_idx),
            tet_map,
            tri_map,
            tri_edge_map,
        )
        r_prim, r_verts, r_edges = _side_expansion(
            rule.right_body_id,
            rule.right_kind,
            int(r_idx),
            tet_map,
            tri_map,
            tri_edge_map,
        )
        _append_canonical_pair(raw_pairs, l_prim, r_prim)
        for lv in l_verts:
            _append_canonical_pair(raw_pairs, lv, r_prim)
        for rv in r_verts:
            _append_canonical_pair(raw_pairs, l_prim, rv)
        if l_edges and r_edges:
            for le in l_edges:
                for re in r_edges:
                    _append_canonical_pair(raw_pairs, le, re)
        elif l_edges and rule.right_kind in ("body", "all"):
            for le in l_edges:
                _append_canonical_pair(raw_pairs, le, r_prim)
        elif r_edges and rule.left_kind in ("body", "all"):
            for re in r_edges:
                _append_canonical_pair(raw_pairs, l_prim, re)


def _expand_filter_rules_host(
    plan: DeformableElementFilterPlan,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    bool,
    bool,
    bool,
]:
    tet_map = {
        body_id: np.asarray(arr, dtype=np.int32)
        for body_id, arr in zip(
            plan.tetrahedral_body_ids, plan.tetrahedral_meshes, strict=True
        )
    }
    tri_map = {
        body_id: np.asarray(arr, dtype=np.int32)
        for body_id, arr in zip(plan.triangle_body_ids, plan.triangle_meshes, strict=True)
    }
    unique_edges_list: list[np.ndarray] = []
    tri_edges_list: list[np.ndarray] = []
    tri_edge_map: dict[int, np.ndarray] = {}
    for body_id in plan.triangle_body_ids:
        u_edges, t_edges, _ = _canonical_triangle_edges(tri_map[body_id])
        unique_edges_list.append(u_edges)
        tri_edges_list.append(t_edges)
        tri_edge_map[body_id] = t_edges

    raw_pairs: list[tuple[int, int]] = []
    has_body_wildcard = any(
        rule.left_kind == "body" or rule.right_kind == "body" for rule in plan.rules
    )
    has_all_wildcard = any(
        rule.left_kind == "all" or rule.right_kind == "all" for rule in plan.rules
    )
    has_global_wildcard = any(
        (rule.left_kind == "all" and rule.left_body_id == ANY_BODY_ID)
        or (rule.right_kind == "all" and rule.right_body_id == ANY_BODY_ID)
        for rule in plan.rules
    )
    for rule in plan.rules:
        _expand_single_rule_host(rule, tet_map, tri_map, tri_edge_map, raw_pairs)

    if not raw_pairs:
        empty = np.zeros((0,), dtype=np.int64)
        return (
            empty,
            empty,
            tuple(unique_edges_list),
            tuple(tri_edges_list),
            has_body_wildcard,
            has_all_wildcard,
            has_global_wildcard,
        )

    sorted_unique = sorted(set(raw_pairs))
    left_arr = np.asarray([pair[0] for pair in sorted_unique], dtype=np.int64)
    right_arr = np.asarray([pair[1] for pair in sorted_unique], dtype=np.int64)
    return (
        left_arr,
        right_arr,
        tuple(unique_edges_list),
        tuple(tri_edges_list),
        has_body_wildcard,
        has_all_wildcard,
        has_global_wildcard,
    )


def _body_wildcard_key(keys: Array, wildcard_code: int, /) -> Array:
    body_shift = jnp.asarray(_BODY_SHIFT, dtype=jnp.int64)
    body_mask = jnp.asarray(_BODY_MASK, dtype=jnp.int64)
    kind_shift = jnp.asarray(_KIND_SHIFT, dtype=jnp.int64)
    body_ids = (keys >> body_shift) & body_mask
    code = jnp.asarray(wildcard_code, dtype=jnp.int64)
    return (code << kind_shift) | (body_ids << body_shift)


def _binary_search_sorted_pairs(
    table_left: Array,
    table_right: Array,
    query_left: Array,
    query_right: Array,
    pair_count: int,
    search_steps: int,
    /,
) -> Array:
    q_lo = jnp.minimum(query_left, query_right)
    q_hi = jnp.maximum(query_left, query_right)
    count = jnp.asarray(pair_count, dtype=jnp.int32)
    last_idx = jnp.asarray(pair_count - 1, dtype=jnp.int32)
    lo_init = jnp.zeros(q_lo.shape, dtype=jnp.int32)
    hi_init = jnp.full(q_lo.shape, pair_count, dtype=jnp.int32)

    def step(_: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = carry
        mid = (lo + hi) >> jnp.asarray(1, dtype=jnp.int32)
        safe_mid = jnp.minimum(mid, last_idx)
        m_left = table_left[safe_mid]
        m_right = table_right[safe_mid]
        less = (m_left < q_lo) | ((m_left == q_lo) & (m_right < q_hi))
        next_lo = jnp.where(less, mid + jnp.asarray(1, dtype=jnp.int32), lo)
        next_hi = jnp.where(less, hi, mid)
        return next_lo, next_hi

    lo_final, _ = jax.lax.fori_loop(0, search_steps, step, (lo_init, hi_init))
    safe_lo = jnp.minimum(lo_final, last_idx)
    return (
        (lo_final < count)
        & (table_left[safe_lo] == q_lo)
        & (table_right[safe_lo] == q_hi)
    )


@final
class PreparedDeformableElementFilter(StrictModule, NonTrainableState):
    """Immutable sorted ``int64`` key-pair exclusion table with ``O(log K)`` JAX query."""

    __strict_contract__ = True

    plan: DeformableElementFilterPlan
    sorted_left_keys: Int64[FilterPairDim]
    sorted_right_keys: Int64[FilterPairDim]
    triangle_body_ids: tuple[int, ...] = eqx.field(static=True)
    unique_triangle_edges: tuple[Array, ...]
    triangle_edge_indices: tuple[Array, ...]
    pair_count: int = eqx.field(static=True)
    search_steps: int = eqx.field(static=True)
    has_body_wildcards: bool = eqx.field(static=True)
    has_all_wildcards: bool = eqx.field(static=True)
    has_global_wildcards: bool = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: DeformableElementFilterPlan, /) -> None:
        (
            left_keys,
            right_keys,
            unique_edges,
            tri_edges,
            has_body,
            has_all,
            has_global,
        ) = _expand_filter_rules_host(plan)
        pair_count = left_keys.shape[0]
        search_steps = pair_count.bit_length() if pair_count > 0 else 0

        self.plan = plan
        self.sorted_left_keys = jnp.asarray(left_keys, dtype=jnp.int64)
        self.sorted_right_keys = jnp.asarray(right_keys, dtype=jnp.int64)
        self.triangle_body_ids = plan.triangle_body_ids
        self.unique_triangle_edges = tuple(
            jnp.asarray(edges, dtype=jnp.int32) for edges in unique_edges
        )
        self.triangle_edge_indices = tuple(
            jnp.asarray(t_edges, dtype=jnp.int32) for t_edges in tri_edges
        )
        self.pair_count = pair_count
        self.search_steps = search_steps
        self.has_body_wildcards = has_body
        self.has_all_wildcards = has_all
        self.has_global_wildcards = has_global
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-deformable-element-filter",
                "plan": plan.plan_id,
                "sorted_left_keys": array_tree_fingerprint(left_keys),
                "sorted_right_keys": array_tree_fingerprint(right_keys),
            }
        )

    def triangle_edges_for_body(self, body_id: int, /) -> tuple[Array, Array]:
        """Return ``(unique_edges, per_triangle_edge_indices)`` for a triangle body."""
        target = _validate_body_id(body_id, "body_id")
        if target not in self.triangle_body_ids:
            raise ValueError(
                f"body_id={target} has no registered triangle mesh in this filter."
            )
        slot = self.triangle_body_ids.index(target)
        return self.unique_triangle_edges[slot], self.triangle_edge_indices[slot]

    def is_excluded(
        self,
        left_keys: ArrayLike,
        right_keys: ArrayLike,
        /,
    ) -> Array:
        """Pure-JAX ``O(log K)`` binary-search exclusion query on packed ``int64`` keys."""
        l_raw = jnp.asarray(left_keys)
        r_raw = jnp.asarray(right_keys)
        if not (
            jnp.issubdtype(l_raw.dtype, jnp.integer)
            and jnp.issubdtype(r_raw.dtype, jnp.integer)
        ):
            raise TypeError("left_keys and right_keys must be integer packed-key arrays.")
        l_keys, r_keys = jnp.broadcast_arrays(
            l_raw.astype(jnp.int64), r_raw.astype(jnp.int64)
        )
        if self.pair_count == 0:
            return jnp.zeros(l_keys.shape, dtype=jnp.bool_)

        def lookup(ql: Array, qr: Array) -> Array:
            return _binary_search_sorted_pairs(
                self.sorted_left_keys,
                self.sorted_right_keys,
                ql,
                qr,
                self.pair_count,
                self.search_steps,
            )

        excluded = lookup(l_keys, r_keys)
        if self.has_body_wildcards:
            l_body = _body_wildcard_key(l_keys, int(ElementFilterKeyKind.BODY))
            r_body = _body_wildcard_key(r_keys, int(ElementFilterKeyKind.BODY))
            excluded = (
                excluded
                | lookup(l_body, r_keys)
                | lookup(l_keys, r_body)
                | lookup(l_body, r_body)
            )
        if self.has_all_wildcards:
            l_all = _body_wildcard_key(l_keys, int(ElementFilterKeyKind.ALL))
            r_all = _body_wildcard_key(r_keys, int(ElementFilterKeyKind.ALL))
            excluded = (
                excluded
                | lookup(l_all, r_keys)
                | lookup(l_keys, r_all)
                | lookup(l_all, r_all)
            )
            if self.has_body_wildcards:
                l_body = _body_wildcard_key(l_keys, int(ElementFilterKeyKind.BODY))
                r_body = _body_wildcard_key(r_keys, int(ElementFilterKeyKind.BODY))
                excluded = excluded | lookup(l_all, r_body) | lookup(l_body, r_all)
        if self.has_global_wildcards:
            global_key = jnp.full(
                l_keys.shape,
                pack_element_filter_key(ANY_BODY_ID, "all", 0),
                dtype=jnp.int64,
            )
            l_body = _body_wildcard_key(l_keys, int(ElementFilterKeyKind.BODY))
            r_body = _body_wildcard_key(r_keys, int(ElementFilterKeyKind.BODY))
            l_all = _body_wildcard_key(l_keys, int(ElementFilterKeyKind.ALL))
            r_all = _body_wildcard_key(r_keys, int(ElementFilterKeyKind.ALL))
            excluded = (
                excluded
                | lookup(global_key, r_keys)
                | lookup(l_keys, global_key)
                | lookup(global_key, r_body)
                | lookup(l_body, global_key)
                | lookup(global_key, r_all)
                | lookup(l_all, global_key)
                | lookup(global_key, global_key)
            )
        return excluded


__all__ = [
    "ANY_BODY_ID",
    "DeformableElementFilterPlan",
    "ElementExclusionRule",
    "ElementFilterFeatureKind",
    "ElementFilterKeyKind",
    "ElementFilterTargetKind",
    "FilterPairDim",
    "PreparedDeformableElementFilter",
    "RulePairDim",
    "pack_element_filter_key",
    "pack_element_filter_keys",
    "unpack_element_filter_key",
]
