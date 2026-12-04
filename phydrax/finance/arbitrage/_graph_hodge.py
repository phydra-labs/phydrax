#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from operator import index
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...combinatorial import (
    CapacitatedFlowSpace,
    CombinatorialCertificate,
    CombinatorialResult,
    CombinatorialStatus,
    CycleCancelingMinCostFlow,
    FlowDecision,
    LinearCombinatorialProblem,
    solve_combinatorial,
)
from ...exterior import DiscreteForm, FormType
from ...linalg import (
    ArraySpace,
    DenseLinearOperator,
    DenseSVD,
    HilbertComplex,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolveStatus,
    solve as solve_linear,
)
from ...sparse import EdgeRelation
from ...typing import checked


_INT32_MAX = int(np.iinfo(np.int32).max)


def _validate_asset_ids(asset_ids: Sequence[str], /) -> tuple[str, ...]:
    if isinstance(asset_ids, (str, bytes)):
        raise TypeError(
            "asset_ids must be a sequence of unique asset identifier strings."
        )
    labels = tuple(str(value).strip() for value in asset_ids)
    if len(labels) < 2:
        raise ValueError("RelativePricingGraph requires at least two assets.")
    if any(not label for label in labels):
        raise ValueError("asset_ids must contain nonempty identifiers.")
    if len(set(labels)) != len(labels):
        raise ValueError("asset_ids must be unique.")
    return labels


def _validate_edge_indices(values: ArrayLike, num_assets: int, name: str, /) -> Array:
    arr = jnp.asarray(values)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a nonempty one-dimensional integer array.")
    if jnp.issubdtype(arr.dtype, jnp.bool_) or not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError(f"{name} must have an integer dtype.")
    indices = arr.astype(jnp.int32)
    if bool(jnp.any((indices < 0) | (indices >= num_assets))):
        raise ValueError(f"{name} contains vertex index outside [0, {num_assets}).")
    return indices


def _validate_capacities(values: ArrayLike | None, edge_count: int, /) -> Array:
    if values is None:
        return jnp.ones((edge_count,), dtype=jnp.int32)
    raw = jnp.asarray(values)
    if raw.shape != (edge_count,):
        raise ValueError(
            f"edge_capacities must have shape ({edge_count},); got {raw.shape}."
        )
    if jnp.issubdtype(raw.dtype, jnp.bool_) or jnp.issubdtype(
        raw.dtype, jnp.complexfloating
    ):
        raise TypeError("edge_capacities must contain nonnegative integers.")
    if jnp.issubdtype(raw.dtype, jnp.integer):
        host = np.asarray(raw, dtype=np.int64)
        if np.any(host < 0) or np.any(host > _INT32_MAX):
            raise ValueError("edge_capacities must be nonnegative and fit within int32.")
        return jnp.asarray(host, dtype=jnp.int32)
    if jnp.issubdtype(raw.dtype, jnp.floating):
        host_f = np.asarray(raw, dtype=np.float64)
        if (
            not np.all(np.isfinite(host_f))
            or np.any(host_f < 0.0)
            or np.any(host_f != np.floor(host_f))
            or np.any(host_f > float(_INT32_MAX))
        ):
            raise ValueError("edge_capacities must be finite nonnegative exact integers.")
        return jnp.asarray(host_f.astype(np.int32), dtype=jnp.int32)
    raise TypeError("edge_capacities must have an integer or exact-integral real dtype.")


@final
class RelativePricingGraph(StrictModule):
    """Market- and venue-agnostic directed graph of positive relative exchange ratios."""

    source_indices: Array
    target_indices: Array
    exchange_ratios: Array
    edge_fees: Array
    edge_capacities: Array
    asset_ids: tuple[str, ...] = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        asset_ids: Sequence[str],
        source_indices: ArrayLike,
        target_indices: ArrayLike,
        exchange_ratios: ArrayLike,
        /,
        *,
        edge_fees: ArrayLike | None = None,
        edge_capacities: ArrayLike | None = None,
        graph_id: str | None = None,
    ) -> None:
        labels = _validate_asset_ids(asset_ids)
        num_assets = len(labels)
        sources = _validate_edge_indices(source_indices, num_assets, "source_indices")
        targets = _validate_edge_indices(target_indices, num_assets, "target_indices")
        if targets.shape != sources.shape:
            raise ValueError("source_indices and target_indices must share one shape.")
        if bool(jnp.any(sources == targets)):
            raise ValueError("RelativePricingGraph does not permit self-loop edges.")
        edge_count = sources.shape[0]

        ratios_raw = jnp.asarray(exchange_ratios)
        if jnp.issubdtype(ratios_raw.dtype, jnp.complexfloating) or jnp.issubdtype(
            ratios_raw.dtype, jnp.bool_
        ):
            raise TypeError("exchange_ratios must be real-valued.")
        ratios = ratios_raw.astype(jnp.float64)
        if ratios.shape != (edge_count,):
            raise ValueError(
                f"exchange_ratios must have shape ({edge_count},); got {ratios.shape}."
            )
        if bool(jnp.any(~jnp.isfinite(ratios)) | jnp.any(ratios <= 0.0)):
            raise ValueError("exchange_ratios must be finite and strictly positive.")

        if edge_fees is None:
            fees = jnp.zeros((edge_count,), dtype=jnp.float64)
        else:
            fees_raw = jnp.asarray(edge_fees)
            if jnp.issubdtype(fees_raw.dtype, jnp.complexfloating) or jnp.issubdtype(
                fees_raw.dtype, jnp.bool_
            ):
                raise TypeError("edge_fees must be real-valued.")
            fees = fees_raw.astype(jnp.float64)
            if fees.shape != (edge_count,):
                raise ValueError(
                    f"edge_fees must have shape ({edge_count},); got {fees.shape}."
                )
            if bool(jnp.any(~jnp.isfinite(fees)) | jnp.any(fees < 0.0)):
                raise ValueError("edge_fees must be finite and nonnegative.")

        capacities = _validate_capacities(edge_capacities, edge_count)
        if graph_id is None:
            identifier = canonical_fingerprint(
                {
                    "kind": "relative-pricing-graph",
                    "asset_ids": list(labels),
                    "topology": array_tree_fingerprint((sources, targets)),
                    "ratios": array_tree_fingerprint(ratios),
                    "fees": array_tree_fingerprint(fees),
                    "capacities": array_tree_fingerprint(capacities),
                }
            )
        else:
            identifier = str(graph_id).strip()
            if not identifier:
                raise ValueError("graph_id must be nonempty when supplied.")

        self.source_indices = sources
        self.target_indices = targets
        self.exchange_ratios = ratios
        self.edge_fees = fees
        self.edge_capacities = capacities
        self.asset_ids = labels
        self.graph_id = identifier

    @property
    def num_assets(self) -> int:
        return len(self.asset_ids)

    @property
    def num_edges(self) -> int:
        return self.source_indices.shape[0]

    @property
    def log_exchange_ratios(self) -> Array:
        return jnp.log(self.exchange_ratios)

    @property
    def net_edge_costs(self) -> Array:
        """Negative net log-return per unit directed flow: ``-log(R_e) + fee_e``."""
        return -jnp.log(self.exchange_ratios) + self.edge_fees


@final
class HodgePricingDecomposition(StrictModule):
    """Exact discrete Hodge decomposition ``omega = d(phi) + delta(psi) + h``."""

    graph: RelativePricingGraph
    hilbert_complex: HilbertComplex
    edge_form: DiscreteForm
    boundary_1: Array
    boundary_2: Array
    edge_discrepancies: Array
    log_fair_values: Array
    implied_fair_values: Array
    cycle_potentials: Array
    exact_component: Array
    coexact_component: Array
    harmonic_component: Array
    curl: Array
    exact_energy: Array
    coexact_energy: Array
    harmonic_energy: Array
    arbitrage_inconsistency_norm: Array
    orthogonality_residual: Array
    reconstruction_residual: Array
    divergence_residual: Array
    curl_residual: Array
    nilpotency_residual: Array
    exact_solve_status: Array
    coexact_solve_status: Array
    valid: Array
    faces: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    include_fees: bool = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)


@final
class CapacitatedArbitrageResult(StrictModule):
    """Optimal fee- and capacity-bounded arbitrage circulation on a pricing graph."""

    graph: RelativePricingGraph
    flow_space: CapacitatedFlowSpace
    edge_costs: Array
    optimal_flow: Array
    gross_log_return: Array
    total_fee_cost: Array
    net_log_profit: Array
    capacity_utilization: Array
    total_capacity_utilization: Array
    flow_balance_residual: Array
    arbitrage_detected: Array
    certificate: CombinatorialCertificate
    combinatorial_result: CombinatorialResult
    accepted: Array
    profit_tolerance: float = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True, default=True)


def _build_boundary_1(graph: RelativePricingGraph, /) -> Array:
    """Build oriented incidence matrix ``partial_1`` of shape ``(V, E)``."""
    edge_ids = jnp.arange(graph.num_edges, dtype=jnp.int32)
    boundary = jnp.zeros((graph.num_assets, graph.num_edges), dtype=jnp.float64)
    boundary = boundary.at[graph.source_indices, edge_ids].set(-1.0)
    boundary = boundary.at[graph.target_indices, edge_ids].set(1.0)
    return boundary


def _directed_edge_map(
    sources: np.ndarray, targets: np.ndarray, /
) -> dict[tuple[int, int], int]:
    """Map ordered directed pairs ``(u, v)`` to unique edge indices, refusing parallels."""
    directed: dict[tuple[int, int], int] = {}
    for idx in range(sources.shape[0]):
        pair = (int(sources[idx]), int(targets[idx]))
        if pair in directed:
            raise ValueError(
                f"Duplicate parallel directed edge {pair[0]} -> {pair[1]} is ambiguous "
                "for vertex-indexed Hodge faces."
            )
        directed[pair] = idx
    return directed


def _extract_canonical_triangle_faces(
    sources: np.ndarray, targets: np.ndarray, num_assets: int, /
) -> tuple[tuple[tuple[int, ...], ...], np.ndarray]:
    """Enumerate canonical oriented triangle faces via adjacency intersection."""
    edge_count = sources.shape[0]
    directed = _directed_edge_map(sources, targets)
    undirected: dict[tuple[int, int], tuple[int, float]] = {}
    higher_neighbors: list[set[int]] = [set() for _ in range(num_assets)]
    for idx in range(edge_count):
        u = int(sources[idx])
        v = int(targets[idx])
        pair = (u, v) if u < v else (v, u)
        sign = 1.0 if u < v else -1.0
        if pair not in undirected:
            undirected[pair] = (idx, sign)
            higher_neighbors[pair[0]].add(pair[1])

    faces: list[tuple[int, ...]] = []
    columns: list[np.ndarray] = []

    def append_face(
        vertices: tuple[int, ...],
        entries: tuple[tuple[int, float], ...],
    ) -> None:
        col = np.zeros((edge_count,), dtype=np.float64)
        for edge_idx, weight in entries:
            col[edge_idx] += weight
        faces.append(vertices)
        columns.append(col)

    for i in range(num_assets):
        nbrs_i = higher_neighbors[i]
        if len(nbrs_i) < 2:
            continue
        for j in sorted(nbrs_i):
            common = nbrs_i & higher_neighbors[j]
            if not common:
                continue
            for k in sorted(common):
                fwd = (i, j) in directed and (j, k) in directed and (k, i) in directed
                rev = (i, k) in directed and (k, j) in directed and (j, i) in directed
                if fwd or rev:
                    if fwd:
                        append_face(
                            (i, j, k),
                            (
                                (directed[(i, j)], 1.0),
                                (directed[(j, k)], 1.0),
                                (directed[(k, i)], 1.0),
                            ),
                        )
                    if rev:
                        append_face(
                            (i, k, j),
                            (
                                (directed[(i, k)], 1.0),
                                (directed[(k, j)], 1.0),
                                (directed[(j, i)], 1.0),
                            ),
                        )
                else:
                    e_ij, s_ij = undirected[(i, j)]
                    e_jk, s_jk = undirected[(j, k)]
                    e_ik, s_ik = undirected[(i, k)]
                    append_face(
                        (i, j, k),
                        ((e_ij, s_ij), (e_jk, s_jk), (e_ik, -s_ik)),
                    )

    if not columns:
        return (), np.zeros((edge_count, 0), dtype=np.float64)
    return tuple(faces), np.stack(columns, axis=1)


def _parse_face_vertex(value: int, /) -> int:
    if isinstance(value, bool):
        raise TypeError("Cycle face vertex indices must be integers.")
    return index(value)


def _build_explicit_faces(
    sources: np.ndarray,
    targets: np.ndarray,
    num_assets: int,
    faces: Sequence[Sequence[int]],
    /,
) -> tuple[tuple[tuple[int, ...], ...], np.ndarray]:
    edge_count = sources.shape[0]
    directed = _directed_edge_map(sources, targets)
    canonical_faces: list[tuple[int, ...]] = []
    columns: list[np.ndarray] = []
    for raw_face in faces:
        cycle = tuple(_parse_face_vertex(v) for v in raw_face)
        if len(cycle) < 2 or len(set(cycle)) != len(cycle):
            raise ValueError(
                "Each cycle face must list at least two distinct vertex indices."
            )
        if any(v < 0 or v >= num_assets for v in cycle):
            raise ValueError("Cycle face contains an out-of-range vertex index.")
        col = np.zeros((edge_count,), dtype=np.float64)
        used_edges: set[int] = set()
        for step in range(len(cycle)):
            u = cycle[step]
            v = cycle[(step + 1) % len(cycle)]
            if (u, v) in directed and directed[(u, v)] not in used_edges:
                edge_idx = directed[(u, v)]
                sign = 1.0
            elif (v, u) in directed and directed[(v, u)] not in used_edges:
                edge_idx = directed[(v, u)]
                sign = -1.0
            elif (u, v) in directed or (v, u) in directed:
                raise ValueError(
                    f"Cycle face {cycle} reuses an edge between vertices {u} and {v}; "
                    "explicit faces require distinct edges."
                )
            else:
                raise ValueError(
                    f"Cycle face {cycle} requires missing edge between vertices {u} and {v}."
                )
            used_edges.add(edge_idx)
            col[edge_idx] += sign
        if not np.any(col != 0.0):
            raise ValueError(f"Cycle face {cycle} produced a zero boundary column.")
        canonical_faces.append(cycle)
        columns.append(col)
    if not columns:
        return (), np.zeros((edge_count, 0), dtype=np.float64)
    return tuple(canonical_faces), np.stack(columns, axis=1)


def _build_pricing_hilbert_complex(
    graph: RelativePricingGraph,
    boundary_1: Array,
    boundary_2: Array,
    /,
) -> tuple[str, ArraySpace, ArraySpace, DenseLinearOperator, HilbertComplex]:
    """Construct the 3-space Hilbert complex ``C^0 -> C^1 -> C^2`` for Hodge solves."""
    num_faces = boundary_2.shape[1]
    complex_id = f"pricing-hodge:{graph.graph_id}"
    space_0 = ArraySpace(
        (graph.num_assets,), dtype=jnp.float64, space_id=f"{complex_id}:c0"
    )
    space_1 = ArraySpace(
        (graph.num_edges,), dtype=jnp.float64, space_id=f"{complex_id}:c1"
    )
    space_2 = ArraySpace((num_faces,), dtype=jnp.float64, space_id=f"{complex_id}:c2")
    d0_op = DenseLinearOperator(
        boundary_1.T, source=space_0, target=space_1, operator_id=f"{complex_id}:d0"
    )
    d1_op = DenseLinearOperator(
        boundary_2.T, source=space_1, target=space_2, operator_id=f"{complex_id}:d1"
    )
    hilbert_complex = HilbertComplex(
        (space_0, space_1, space_2),
        (d0_op, d1_op),
        complex_id=complex_id,
    )
    return complex_id, space_1, space_2, d0_op, hilbert_complex


def _solve_hodge_components(
    complex_id: str,
    d0_op: DenseLinearOperator,
    boundary_1: Array,
    boundary_2: Array,
    space_1: ArraySpace,
    space_2: ArraySpace,
    omega: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Solve the orthogonal exact and coexact SVD least-squares projections."""
    svd_policy = LinearSolvePolicy(DenseSVD())
    exact_solve = solve_linear(
        LeastSquaresProblem(d0_op, problem_id=f"{complex_id}:exact-lsq"),
        omega,
        policy=svd_policy,
    )
    log_fair_values = jnp.asarray(exact_solve.value, dtype=jnp.float64)
    exact_component = boundary_1.T @ log_fair_values
    exact_status = jnp.asarray(exact_solve.status, dtype=jnp.int32)

    if boundary_2.shape[1] > 0:
        b2_op = DenseLinearOperator(
            boundary_2,
            source=space_2,
            target=space_1,
            operator_id=f"{complex_id}:boundary2",
        )
        coexact_solve = solve_linear(
            LeastSquaresProblem(b2_op, problem_id=f"{complex_id}:coexact-lsq"),
            omega,
            policy=svd_policy,
        )
        cycle_potentials = jnp.asarray(coexact_solve.value, dtype=jnp.float64)
        coexact_component = boundary_2 @ cycle_potentials
        coexact_status = jnp.asarray(coexact_solve.status, dtype=jnp.int32)
        curl = boundary_2.T @ omega
        nilpotency_residual = jnp.max(jnp.abs(boundary_1 @ boundary_2))
    else:
        cycle_potentials = jnp.zeros((0,), dtype=jnp.float64)
        coexact_component = jnp.zeros_like(omega)
        coexact_status = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
        curl = jnp.zeros((0,), dtype=jnp.float64)
        nilpotency_residual = jnp.asarray(0.0, dtype=jnp.float64)

    harmonic_component = omega - exact_component - coexact_component
    return (
        log_fair_values,
        exact_component,
        cycle_potentials,
        coexact_component,
        harmonic_component,
        curl,
        nilpotency_residual,
        exact_status,
        coexact_status,
    )


def _audit_hodge_decomposition(
    omega: Array,
    boundary_1: Array,
    boundary_2: Array,
    log_fair_values: Array,
    exact_component: Array,
    coexact_component: Array,
    harmonic_component: Array,
    nilpotency_residual: Array,
    exact_status: Array,
    coexact_status: Array,
    tol: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Compute Hodge sector energies, orthogonality/harmonic residuals, and validity."""
    exact_energy = jnp.dot(exact_component, exact_component)
    coexact_energy = jnp.dot(coexact_component, coexact_component)
    harmonic_energy = jnp.dot(harmonic_component, harmonic_component)
    arbitrage_inconsistency_norm = jnp.linalg.norm(coexact_component + harmonic_component)
    orthogonality_residual = jnp.max(
        jnp.stack(
            (
                jnp.abs(jnp.dot(exact_component, coexact_component)),
                jnp.abs(jnp.dot(exact_component, harmonic_component)),
                jnp.abs(jnp.dot(coexact_component, harmonic_component)),
            )
        )
    )
    reconstruction_residual = jnp.linalg.norm(
        omega - exact_component - coexact_component - harmonic_component
    )
    divergence_residual = jnp.linalg.norm(boundary_1 @ harmonic_component)
    curl_residual = (
        jnp.linalg.norm(boundary_2.T @ harmonic_component)
        if boundary_2.shape[1] > 0
        else jnp.asarray(0.0, dtype=jnp.float64)
    )

    scale = jnp.maximum(jnp.dot(omega, omega), jnp.asarray(1.0, dtype=jnp.float64))
    sqrt_scale = jnp.sqrt(scale)
    tol_arr = jnp.asarray(tol, dtype=jnp.float64)
    ok_status = jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
    finite = (
        jnp.all(jnp.isfinite(log_fair_values))
        & jnp.all(jnp.isfinite(exact_component))
        & jnp.all(jnp.isfinite(coexact_component))
        & jnp.all(jnp.isfinite(harmonic_component))
        & jnp.isfinite(orthogonality_residual)
        & jnp.isfinite(reconstruction_residual)
        & jnp.isfinite(divergence_residual)
        & jnp.isfinite(curl_residual)
        & jnp.isfinite(nilpotency_residual)
    )
    valid = (
        finite
        & (exact_status == ok_status)
        & (coexact_status == ok_status)
        & (orthogonality_residual <= tol_arr * scale)
        & (reconstruction_residual <= tol_arr * sqrt_scale)
        & (divergence_residual <= tol_arr * sqrt_scale)
        & (curl_residual <= tol_arr * sqrt_scale)
        & (nilpotency_residual <= tol_arr)
    )
    return (
        exact_energy,
        coexact_energy,
        harmonic_energy,
        arbitrage_inconsistency_norm,
        orthogonality_residual,
        reconstruction_residual,
        divergence_residual,
        curl_residual,
        valid,
    )


@checked
def decompose_pricing_graph_hodge(
    graph: RelativePricingGraph,
    /,
    *,
    faces: Sequence[Sequence[int]] | None = None,
    include_fees: bool = False,
    tolerance: float = 1e-10,
) -> HodgePricingDecomposition:
    """Decompose edge log-price discrepancies into exact, coexact, and harmonic parts."""
    tol = float(tolerance)
    if not isfinite(tol) or tol < 0.0:
        raise ValueError("tolerance must be finite and nonnegative.")

    boundary_1 = _build_boundary_1(graph)
    sources_host = np.asarray(graph.source_indices, dtype=np.int32)
    targets_host = np.asarray(graph.target_indices, dtype=np.int32)
    if faces is None:
        face_tuples, boundary_2_host = _extract_canonical_triangle_faces(
            sources_host, targets_host, graph.num_assets
        )
    else:
        face_tuples, boundary_2_host = _build_explicit_faces(
            sources_host, targets_host, graph.num_assets, faces
        )
    boundary_2 = jnp.asarray(boundary_2_host, dtype=jnp.float64)
    complex_id, space_1, space_2, d0_op, hilbert_complex = _build_pricing_hilbert_complex(
        graph, boundary_1, boundary_2
    )
    omega = graph.net_edge_costs if include_fees else -jnp.log(graph.exchange_ratios)
    edge_form = DiscreteForm(complex_id, FormType(2, 1), omega)

    (
        log_fair_values,
        exact_component,
        cycle_potentials,
        coexact_component,
        harmonic_component,
        curl,
        nilpotency_residual,
        exact_status,
        coexact_status,
    ) = _solve_hodge_components(
        complex_id, d0_op, boundary_1, boundary_2, space_1, space_2, omega
    )
    (
        exact_energy,
        coexact_energy,
        harmonic_energy,
        arbitrage_inconsistency_norm,
        orthogonality_residual,
        reconstruction_residual,
        divergence_residual,
        curl_residual,
        valid,
    ) = _audit_hodge_decomposition(
        omega,
        boundary_1,
        boundary_2,
        log_fair_values,
        exact_component,
        coexact_component,
        harmonic_component,
        nilpotency_residual,
        exact_status,
        coexact_status,
        tol,
    )
    return HodgePricingDecomposition(
        graph,
        hilbert_complex,
        edge_form,
        boundary_1,
        boundary_2,
        omega,
        log_fair_values,
        jnp.exp(log_fair_values),
        cycle_potentials,
        exact_component,
        coexact_component,
        harmonic_component,
        curl,
        exact_energy,
        coexact_energy,
        harmonic_energy,
        arbitrage_inconsistency_norm,
        orthogonality_residual,
        reconstruction_residual,
        divergence_residual,
        curl_residual,
        nilpotency_residual,
        exact_status,
        coexact_status,
        valid,
        face_tuples,
        include_fees,
        tol,
    )


@checked
def extract_capacitated_graph_arbitrage(
    graph: RelativePricingGraph,
    /,
    *,
    method: CycleCancelingMinCostFlow | None = None,
    profit_tolerance: float = 1e-10,
) -> CapacitatedArbitrageResult:
    """Extract optimal fee- and capacity-bounded arbitrage circulations via min-cost flow."""
    if method is not None and not isinstance(method, CycleCancelingMinCostFlow):
        raise TypeError("method must be a CycleCancelingMinCostFlow or None.")
    profit_tol = float(profit_tolerance)
    if not isfinite(profit_tol) or profit_tol < 0.0:
        raise ValueError("profit_tolerance must be finite and nonnegative.")

    relation = EdgeRelation(
        graph.source_indices,
        graph.target_indices,
        source_size=graph.num_assets,
        target_size=graph.num_assets,
    )
    balances = jnp.zeros((graph.num_assets,), dtype=jnp.int32)
    flow_space = CapacitatedFlowSpace(relation, balances, graph.edge_capacities)
    edge_costs = graph.net_edge_costs
    problem = LinearCombinatorialProblem(flow_space, edge_costs)
    solver = CycleCancelingMinCostFlow() if method is None else method
    combinatorial_result = solve_combinatorial(problem, solver)

    decision = combinatorial_result.decision
    if not isinstance(decision, FlowDecision):
        raise RuntimeError("CapacitatedFlowSpace solve must return a FlowDecision.")
    optimal_flow = decision.flow.astype(jnp.int32)
    flow_f = optimal_flow.astype(jnp.float64)
    gross_log_return = jnp.sum(graph.log_exchange_ratios * flow_f)
    total_fee_cost = jnp.sum(graph.edge_fees * flow_f)
    net_log_profit = gross_log_return - total_fee_cost

    cap_f = graph.edge_capacities.astype(jnp.float64)
    has_cap = graph.edge_capacities > 0
    zero_f = jnp.asarray(0.0, dtype=jnp.float64)
    one_f = jnp.asarray(1.0, dtype=jnp.float64)
    capacity_utilization = jnp.where(
        has_cap, flow_f / jnp.where(has_cap, cap_f, one_f), zero_f
    )
    total_cap = jnp.sum(cap_f)
    total_capacity_utilization = jnp.where(
        total_cap > zero_f,
        jnp.sum(flow_f) / jnp.where(total_cap > zero_f, total_cap, one_f),
        zero_f,
    )
    vertex_balance = (
        jnp.zeros((graph.num_assets,), dtype=jnp.int32)
        .at[graph.source_indices]
        .add(optimal_flow)
        .at[graph.target_indices]
        .add(-optimal_flow)
    )
    flow_balance_residual = jnp.max(jnp.abs(vertex_balance))
    accepted = (
        (
            combinatorial_result.status
            == jnp.asarray(int(CombinatorialStatus.OPTIMAL), dtype=jnp.int32)
        )
        & combinatorial_result.certificate.optimality_proven
        & (flow_balance_residual == jnp.asarray(0, dtype=jnp.int32))
    )
    arbitrage_detected = accepted & (
        net_log_profit > jnp.asarray(profit_tol, dtype=jnp.float64)
    )
    return CapacitatedArbitrageResult(
        graph,
        flow_space,
        edge_costs,
        optimal_flow,
        gross_log_return,
        total_fee_cost,
        net_log_profit,
        capacity_utilization,
        total_capacity_utilization,
        flow_balance_residual,
        arbitrage_detected,
        combinatorial_result.certificate,
        combinatorial_result,
        accepted,
        profit_tol,
        True,
    )


__all__ = [
    "CapacitatedArbitrageResult",
    "HodgePricingDecomposition",
    "RelativePricingGraph",
    "decompose_pricing_graph_hodge",
    "extract_capacitated_graph_arbitrage",
]
