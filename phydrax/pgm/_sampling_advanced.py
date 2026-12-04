#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod
from collections import deque
from collections.abc import Iterable
from typing import Generic, Literal, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._compute._csr import (
    csr_compute_available,
    wolff_cluster_step as _native_wolff_cluster_step,
)
from .._jax_config import configuration_values, x64_enabled
from .._sampling import derive_key, SampleAddress
from .._strict import StrictModule
from ..typing import PRNGKey
from ._gibbs import (
    _conditional_logits,
    gibbs_sweep,
    GibbsState,
    GibbsTransitionInfo,
    PreparedChromaticGibbs,
)
from ._model import (
    factor_graph_contains,
    factor_graph_log_score,
    IsingFactorGroup,
    pack_assignments,
)
from ._types import GibbsTransitionStatus


_RANDOM_SCAN_ADDRESS = SampleAddress(
    "factor-graph",
    "random-scan-gibbs",
    target="site",
    role="conditional-sample",
)
_TEMPERING_ADDRESS = SampleAddress(
    "factor-graph",
    "parallel-tempering",
    target="swap",
    role="acceptance",
)


class GibbsScanPolicy(StrictModule):
    """Explicit systematic, random-site, or randomized-color Gibbs schedule."""

    kind: Literal["systematic", "random-scan", "randomized-colors"] = eqx.field(
        static=True
    )
    updates_per_sweep: int | None = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: Literal["systematic", "random-scan", "randomized-colors"] = "systematic",
        /,
        *,
        updates_per_sweep: int | None = None,
    ) -> None:
        if kind not in ("systematic", "random-scan", "randomized-colors"):
            raise ValueError("Unknown Gibbs scan policy.")
        count = None if updates_per_sweep is None else int(updates_per_sweep)
        if count is not None and count < 1:
            raise ValueError("updates_per_sweep must be positive.")
        self.kind = kind
        self.updates_per_sweep = count
        self.policy_id = f"gibbs-scan:{kind}:{count}"


class JointDiscreteBlock(StrictModule):
    """Explicit dependent block whose exact conditional is enumerated under a cap."""

    variables: tuple[int, ...] = eqx.field(static=True)
    maximum_configurations: int = eqx.field(static=True)
    block_id: str = eqx.field(static=True)

    def __init__(
        self, variables: Iterable[int], /, *, maximum_configurations: int = 4096
    ) -> None:
        selected = tuple(variables)
        if not selected or len(set(selected)) != len(selected) or min(selected) < 0:
            raise ValueError("Joint block variables must be unique and non-negative.")
        maximum = int(maximum_configurations)
        if maximum < 1:
            raise ValueError("maximum_configurations must be positive.")
        self.variables = selected
        self.maximum_configurations = maximum
        self.block_id = "joint-block:" + ",".join(str(value) for value in selected)


class ParallelTemperingState(StrictModule):
    """Replica positions and inverse-temperature identity for one base graph."""

    positions: Array
    inverse_temperatures: Array
    base_log_score: Array
    step_index: Array


class ParallelTemperingInfo(StrictModule):
    accepted_swaps: Array
    attempted_swaps: Array
    state_change_fraction: Array


class ParallelTempering(StrictModule):
    """Alternating exact tempered Gibbs sweeps and neighboring replica exchanges."""

    inverse_temperatures: Array
    method_id: str = eqx.field(static=True)

    def __init__(self, inverse_temperatures: ArrayLike, /) -> None:
        values = jnp.asarray(inverse_temperatures, dtype=jnp.float64).reshape((-1,))
        host = np.asarray(values)
        if values.size < 2 or np.any(~np.isfinite(host)) or np.any(host <= 0):
            raise ValueError(
                "inverse_temperatures must contain at least two positive values."
            )
        if np.any(np.diff(host) <= 0):
            raise ValueError("inverse_temperatures must be strictly increasing.")
        self.inverse_temperatures = values
        self.method_id = "parallel-tempering"


class ReducedGibbsResult(StrictModule):
    """Final chain state and fixed-memory online reduction."""

    state: GibbsState
    reduction: object
    root_key: Array
    num_sweeps: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)


_CarryT = TypeVar("_CarryT")
_ReductionT = TypeVar("_ReductionT")


class AbstractChainReducer(StrictModule, Generic[_CarryT, _ReductionT]):
    """Fixed-structure online reduction of correlated chain states."""

    @abstractmethod
    def initialize(self, positions: Array, scores: Array, /) -> _CarryT:
        raise NotImplementedError

    @abstractmethod
    def update(self, carry: _CarryT, positions: Array, scores: Array, /) -> _CarryT:
        raise NotImplementedError

    @abstractmethod
    def finalize(self, carry: _CarryT, /) -> _ReductionT:
        raise NotImplementedError


class MomentReducerState(StrictModule):
    count: Array
    first_sum: Array
    second_sum: Array


class MomentReducer(AbstractChainReducer[MomentReducerState, dict[str, Array]]):
    """Online first and second raw moments over chain states."""

    def initialize(self, positions: Array, scores: Array, /) -> MomentReducerState:
        del scores
        shape = positions.shape[1:]
        return MomentReducerState(
            count=jnp.asarray(0, dtype=jnp.int32),
            first_sum=jnp.zeros(shape, dtype=jnp.float64),
            second_sum=jnp.zeros(shape, dtype=jnp.float64),
        )

    def update(
        self, carry: MomentReducerState, positions: Array, scores: Array, /
    ) -> MomentReducerState:
        del scores
        values = positions.astype("float64")
        return MomentReducerState(
            count=carry.count + values.shape[0],
            first_sum=carry.first_sum + jnp.sum(values, axis=0),
            second_sum=carry.second_sum + jnp.sum(values**2, axis=0),
        )

    def finalize(self, carry: MomentReducerState, /) -> dict[str, Array]:
        denominator = jnp.maximum(carry.count, 1)
        mean = carry.first_sum / denominator
        return {"mean": mean, "variance": carry.second_sum / denominator - mean**2}


class BestStateReducerState(StrictModule):
    position: Array
    score: Array


class BestStateReducer(
    AbstractChainReducer[BestStateReducerState, BestStateReducerState]
):
    """Online highest-score assignment with deterministic first-tie retention."""

    def initialize(self, positions: Array, scores: Array, /) -> BestStateReducerState:
        return BestStateReducerState(
            position=jnp.zeros_like(positions[0]),
            score=jnp.asarray(-jnp.inf, dtype=scores.dtype),
        )

    def update(
        self, carry: BestStateReducerState, positions: Array, scores: Array, /
    ) -> BestStateReducerState:
        index = jnp.argmax(scores)
        replace = scores[index] > carry.score
        return BestStateReducerState(
            position=jnp.where(replace, positions[index], carry.position),
            score=jnp.where(replace, scores[index], carry.score),
        )

    def finalize(self, carry: BestStateReducerState, /) -> BestStateReducerState:
        return carry


def _sample_site(
    prepared: PreparedChromaticGibbs,
    positions: Array,
    variable: int,
    key: PRNGKey,
    sweep_index: Array,
    event_index: int,
    clamped: Array,
) -> tuple[Array, Array, Array]:
    chain_count = positions.shape[0]
    chain_indices = jnp.arange(chain_count, dtype=jnp.uint32)
    logits = jax.vmap(lambda position: _conditional_logits(prepared, position, variable))(
        positions
    )
    feasible = jnp.any(jnp.isfinite(logits), axis=-1)
    keys = jax.vmap(
        lambda chain: derive_key(
            key,
            _RANDOM_SCAN_ADDRESS,
            chain,
            sweep_index,
            event_index,
            variable,
        )
    )(chain_indices)
    selected = jax.vmap(lambda subkey, values: jr.categorical(subkey, values))(
        keys,
        jnp.where(feasible[:, None], logits, 0.0),
    ).astype(jnp.int32)
    fixed = clamped[:, variable]
    current = positions[:, variable]
    selected = jnp.where(feasible & ~fixed, selected, current)
    return positions.at[:, variable].set(selected), feasible | fixed, selected != current


def gibbs_sweep_with_policy(
    prepared: PreparedChromaticGibbs,
    state: GibbsState,
    key: PRNGKey,
    policy: GibbsScanPolicy,
    /,
    *,
    clamped: ArrayLike | None = None,
) -> tuple[GibbsState, GibbsTransitionInfo]:
    """Advance a systematic, random-site, or randomized-color exact Gibbs sweep."""
    if policy.kind == "systematic" and (
        clamped is None or jnp.asarray(clamped).ndim == 1
    ):
        return gibbs_sweep(prepared, state, key, clamped=clamped)
    masks = (
        jnp.zeros_like(state.positions, dtype=jnp.bool_)
        if clamped is None
        else jnp.broadcast_to(
            jnp.asarray(clamped, dtype=jnp.bool_), state.positions.shape
        )
    )
    if masks.shape != state.positions.shape:
        raise ValueError("clamped must broadcast to (chain, variable).")
    positions = state.positions
    valid = jnp.ones((state.num_chains,), dtype=jnp.bool_)
    changed = jnp.zeros((state.num_chains,), dtype=jnp.int32)
    if policy.kind == "random-scan":
        count = (
            prepared.graph.num_variables
            if policy.updates_per_sweep is None
            else policy.updates_per_sweep
        )
        variables = jr.randint(
            derive_key(key, _RANDOM_SCAN_ADDRESS, state.sweep_index),
            (count,),
            0,
            prepared.graph.num_variables,
        )
        for index in range(count):
            branches = tuple(
                lambda current, variable=variable, event=index: _sample_site(
                    prepared,
                    current,
                    variable,
                    key,
                    state.sweep_index,
                    event,
                    masks,
                )
                for variable in range(prepared.graph.num_variables)
            )
            positions, site_valid, site_changed = jax.lax.switch(
                variables[index],
                branches,
                positions,
            )
            valid = valid & site_valid
            changed = changed + site_changed.astype(jnp.int32)
        attempted_updates = count
    else:

        def update_stage(
            current: tuple[Array, Array, Array],
            stage: tuple[int, ...],
            event_offset: int,
        ) -> tuple[Array, Array, Array]:
            stage_positions, stage_valid, stage_changed = current
            snapshot = stage_positions
            for local_index, variable in enumerate(stage):
                updated, site_valid, site_changed = _sample_site(
                    prepared,
                    snapshot,
                    variable,
                    key,
                    state.sweep_index,
                    event_offset + local_index,
                    masks,
                )
                stage_positions = stage_positions.at[:, variable].set(
                    updated[:, variable]
                )
                stage_valid = stage_valid & site_valid
                stage_changed = stage_changed + site_changed.astype(jnp.int32)
            return stage_positions, stage_valid, stage_changed

        if policy.kind == "systematic":
            for stage_index, stage in enumerate(prepared.stages):
                positions, valid, changed = update_stage(
                    (positions, valid, changed),
                    stage,
                    stage_index * prepared.graph.num_variables,
                )
        else:
            order = jr.permutation(
                derive_key(key, _RANDOM_SCAN_ADDRESS, state.sweep_index),
                jnp.arange(len(prepared.stages)),
            )
            for order_index in range(len(prepared.stages)):
                branches = tuple(
                    lambda current, stage=stage, event=order_index: update_stage(
                        current,
                        stage,
                        event * prepared.graph.num_variables,
                    )
                    for stage in prepared.stages
                )
                positions, valid, changed = jax.lax.switch(
                    order[order_index],
                    branches,
                    (positions, valid, changed),
                )
        attempted_updates = prepared.graph.num_variables
    scores = prepared.precision.accumulation(
        factor_graph_log_score(prepared.graph, positions)
    )
    valid = valid & jnp.isfinite(scores)
    accepted = state.valid & valid
    next_state = GibbsState(
        positions,
        scores,
        valid=accepted,
        sweep_index=state.sweep_index + 1,
    )
    return next_state, GibbsTransitionInfo(
        status=jnp.where(
            ~state.valid,
            int(GibbsTransitionStatus.INVALID_STATE),
            jnp.where(
                valid,
                int(GibbsTransitionStatus.SUCCESS),
                int(GibbsTransitionStatus.INFEASIBLE_CONDITIONAL),
            ),
        ),
        valid=accepted,
        invalid_conditional_count=(~valid).astype(jnp.int32),
        state_change_fraction=changed.astype("float64") / max(attempted_updates, 1),
    )


def joint_block_sweep(
    prepared: PreparedChromaticGibbs,
    state: GibbsState,
    block: JointDiscreteBlock,
    key: PRNGKey,
    /,
) -> tuple[GibbsState, GibbsTransitionInfo]:
    """Sample one dependent block exactly by bounded conditional enumeration."""
    graph = prepared.graph
    if max(block.variables) >= graph.num_variables:
        raise ValueError("Joint block variable is outside the graph.")
    cards = tuple(
        int(graph._host_topology.cardinalities[index]) for index in block.variables
    )
    count = int(np.prod(cards))
    if count > block.maximum_configurations:
        raise ValueError("Joint block conditional exceeds maximum_configurations.")
    configurations = jnp.asarray(tuple(np.ndindex(cards)), dtype=jnp.int32)
    chain_indices = jnp.arange(state.num_chains, dtype=jnp.uint32)

    def one(position: Array, chain: Array) -> tuple[Array, Array, Array]:
        candidates = jnp.broadcast_to(position, (count, graph.num_variables))
        candidates = candidates.at[:, jnp.asarray(block.variables)].set(configurations)
        scores = prepared.precision.accumulation(
            factor_graph_log_score(graph, candidates)
        )
        subkey = derive_key(
            key,
            _RANDOM_SCAN_ADDRESS,
            chain,
            state.sweep_index,
            *block.variables,
        )
        feasible = jnp.any(jnp.isfinite(scores))
        selected = jr.categorical(subkey, jnp.where(feasible, scores, 0.0))
        updated = jnp.where(feasible, candidates[selected], position)
        return updated, feasible, jnp.any(updated != position)

    positions, valid, changed = jax.vmap(one)(state.positions, chain_indices)
    scores = prepared.precision.accumulation(factor_graph_log_score(graph, positions))
    accepted = state.valid & valid
    next_state = GibbsState(
        positions,
        scores,
        valid=accepted,
        sweep_index=state.sweep_index + 1,
    )
    return next_state, GibbsTransitionInfo(
        status=jnp.where(
            ~state.valid,
            int(GibbsTransitionStatus.INVALID_STATE),
            jnp.where(
                valid,
                int(GibbsTransitionStatus.SUCCESS),
                int(GibbsTransitionStatus.INFEASIBLE_CONDITIONAL),
            ),
        ),
        valid=accepted,
        invalid_conditional_count=(~valid).astype(jnp.int32),
        state_change_fraction=changed.astype("float64"),
    )


def initialize_parallel_tempering(
    prepared: PreparedChromaticGibbs,
    positions: ArrayLike,
    method: ParallelTempering,
    /,
) -> ParallelTemperingState:
    states = pack_assignments(prepared.graph, positions)
    expected = (method.inverse_temperatures.shape[0], prepared.graph.num_variables)
    if states.shape != expected:
        raise ValueError(f"positions must have shape {expected}.")
    if not bool(jnp.all(factor_graph_contains(prepared.graph, states))):
        raise ValueError("Every replica must start inside graph support.")
    scores = prepared.precision.accumulation(
        factor_graph_log_score(prepared.graph, states)
    )
    if not bool(jnp.all(jnp.isfinite(scores))):
        raise ValueError("Every replica must start in finite graph support.")
    return ParallelTemperingState(
        positions=states,
        inverse_temperatures=method.inverse_temperatures,
        base_log_score=scores,
        step_index=jnp.asarray(0, dtype=jnp.uint32),
    )


def parallel_tempering_step(
    prepared: PreparedChromaticGibbs,
    state: ParallelTemperingState,
    key: PRNGKey,
    /,
) -> tuple[ParallelTemperingState, ParallelTemperingInfo]:
    """Advance tempered replicas and apply alternating neighboring exchange moves."""
    positions = state.positions
    replicas = positions.shape[0]

    def update(replica: Array) -> tuple[Array, Array]:
        position = positions[replica]
        changed = jnp.zeros((), dtype=jnp.float64)
        # Scaling all factor scores yields the correct tempered scalar conditional.
        for stage in prepared.stages:
            for variable in stage:
                logits = _conditional_logits(prepared, position, variable)
                logits = state.inverse_temperatures[replica] * logits
                subkey = derive_key(
                    key,
                    _RANDOM_SCAN_ADDRESS,
                    replica,
                    state.step_index,
                    variable,
                )
                selected = jr.categorical(subkey, logits).astype(jnp.int32)
                changed = changed + (selected != position[variable]).astype(jnp.float64)
                position = position.at[variable].set(selected)
        return position, changed

    positions, changed = jax.lax.map(update, jnp.arange(replicas, dtype=jnp.int32))
    scores = prepared.precision.accumulation(
        factor_graph_log_score(prepared.graph, positions)
    )
    parity = state.step_index % 2
    left = jnp.arange(replicas - 1, dtype=jnp.int32)
    attempted = left % 2 == parity
    log_ratio = (state.inverse_temperatures[:-1] - state.inverse_temperatures[1:]) * (
        scores[1:] - scores[:-1]
    )
    draws = jax.vmap(
        lambda edge: jr.uniform(
            derive_key(key, _TEMPERING_ADDRESS, state.step_index, edge)
        )
    )(left)
    accepted = attempted & (jnp.log(draws) < jnp.minimum(log_ratio, 0.0))
    zero = jnp.zeros((1,), dtype=jnp.int32)
    partner = (
        jnp.arange(replicas, dtype=jnp.int32)
        + jnp.concatenate((accepted.astype(jnp.int32), zero))
        - jnp.concatenate((zero, accepted.astype(jnp.int32)))
    )
    positions = positions[partner]
    scores = scores[partner]
    return ParallelTemperingState(
        positions=positions,
        inverse_temperatures=state.inverse_temperatures,
        base_log_score=scores,
        step_index=state.step_index + 1,
    ), ParallelTemperingInfo(
        accepted_swaps=accepted,
        attempted_swaps=attempted,
        state_change_fraction=changed / max(prepared.graph.num_variables, 1),
    )


def reduce_gibbs_chain(
    prepared: PreparedChromaticGibbs,
    state: GibbsState,
    reducer: AbstractChainReducer[_CarryT, _ReductionT],
    /,
    *,
    key: PRNGKey,
    num_sweeps: int,
    policy: GibbsScanPolicy | None = None,
) -> ReducedGibbsResult:
    """Run Gibbs transitions while retaining only a fixed-size online reduction."""
    sweeps = int(num_sweeps)
    if sweeps < 1:
        raise ValueError("num_sweeps must be positive.")
    selected = GibbsScanPolicy() if policy is None else policy
    if not isinstance(selected, GibbsScanPolicy):
        raise TypeError("policy must be GibbsScanPolicy or None.")
    reduction = reducer.initialize(state.positions, state.log_score)

    def step(
        carry: tuple[GibbsState, _CarryT], _: None
    ) -> tuple[tuple[GibbsState, _CarryT], None]:
        chain_state, reducer_state = carry
        updated, _info = gibbs_sweep_with_policy(
            prepared,
            chain_state,
            key,
            selected,
        )
        reduced = reducer.update(
            reducer_state,
            updated.positions,
            updated.log_score,
        )
        return (updated, reduced), None

    (final_state, final_reduction), _ = jax.lax.scan(
        step,
        (state, reduction),
        xs=None,
        length=sweeps,
    )
    return ReducedGibbsResult(
        state=final_state,
        reduction=reducer.finalize(final_reduction),
        root_key=key,
        num_sweeps=sweeps,
        policy_id=selected.policy_id,
    )


def wolff_cluster_step(
    prepared: PreparedChromaticGibbs,
    position: ArrayLike,
    key: PRNGKey,
    /,
    *,
    inverse_temperature: float = 1.0,
) -> Array:
    """Apply one exact eager Wolff update to a zero-field ferromagnetic Ising graph."""
    beta = float(inverse_temperature)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("inverse_temperature must be finite and positive.")
    graph = prepared.graph
    raw_state = np.asarray(position)
    if raw_state.shape != (graph.num_variables,):
        raise ValueError("position must have one state per graph variable.")
    if not np.issubdtype(raw_state.dtype, np.integer):
        raise TypeError("position must contain integers.")
    cardinalities = graph._host_topology.cardinalities
    if np.any(raw_state < 0) or np.any(raw_state >= cardinalities):
        raise ValueError("position contains values outside graph support.")
    state = raw_state.astype(np.int32, copy=True)
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(graph.num_variables)]
    for group, scope in zip(graph.factor_groups, graph._host_topology.factor_scopes):
        if not isinstance(group, IsingFactorGroup):
            raise TypeError("Wolff updates require IsingFactorGroup factors only.")
        scope_array = np.asarray(scope, dtype=np.int32)
        arity = scope_array.shape[1]
        if arity == 1:
            if np.any(np.asarray(group.weights) != 0.0):
                raise ValueError("Wolff updates require zero unary fields.")
        elif arity == 2:
            weights = np.asarray(group.weights)
            if np.any(weights < 0.0):
                raise ValueError("Wolff updates require ferromagnetic couplings.")
            for factor in range(scope_array.shape[0]):
                weight = float(weights[factor])
                left = int(scope_array[factor, 0])
                right = int(scope_array[factor, 1])
                adjacency[left].append((right, weight))
                adjacency[right].append((left, weight))
        else:
            raise ValueError("Wolff updates support unary and pairwise Ising factors.")
    if (
        csr_compute_available()
        and jr.key_impl(key) == "threefry2x32"
        and bool(configuration_values().get("jax_threefry_partitionable", False))
    ):
        num_vars = graph.num_variables
        adj_offsets = np.empty((num_vars + 1,), dtype=np.int64)
        adj_offsets[0] = 0
        flat_neighbors: list[int] = []
        flat_couplings: list[float] = []
        for idx, edges in enumerate(adjacency):
            for neighbor, coupling in edges:
                flat_neighbors.append(neighbor)
                flat_couplings.append(coupling)
            adj_offsets[idx + 1] = len(flat_neighbors)
        raw_bits = np.asarray(jr.key_data(key), dtype=np.uint32).reshape((-1,))
        updated = _native_wolff_cluster_step(
            adj_offsets,
            np.asarray(flat_neighbors, dtype=np.int32),
            np.asarray(flat_couplings, dtype=np.float64),
            state,
            beta=beta,
            key_k0=raw_bits[0].item(),
            key_k1=raw_bits[1].item(),
            address_token=_RANDOM_SCAN_ADDRESS.token,
            use_x64=x64_enabled(),
        )
        return jnp.asarray(updated, dtype=jnp.int32)

    seed = int(jr.randint(key, (), 0, graph.num_variables))
    cluster = {seed}
    pending = deque([seed])
    counter = 0
    while pending:
        source = pending.popleft()
        for target, coupling in adjacency[source]:
            subkey = derive_key(key, _RANDOM_SCAN_ADDRESS, counter, source, target)
            counter += 1
            probability = 1.0 - np.exp(-2.0 * beta * coupling)
            if (
                state[target] == state[source]
                and target not in cluster
                and float(jr.uniform(subkey)) < probability
            ):
                cluster.add(target)
                pending.append(target)
    indices = np.asarray(sorted(cluster), dtype=np.int32)
    state[indices] = 1 - state[indices]
    return jnp.asarray(state)


__all__ = [
    "AbstractChainReducer",
    "BestStateReducer",
    "BestStateReducerState",
    "GibbsScanPolicy",
    "JointDiscreteBlock",
    "MomentReducer",
    "MomentReducerState",
    "ParallelTempering",
    "ParallelTemperingInfo",
    "ReducedGibbsResult",
    "ParallelTemperingState",
    "gibbs_sweep_with_policy",
    "initialize_parallel_tempering",
    "joint_block_sweep",
    "reduce_gibbs_chain",
    "parallel_tempering_step",
    "wolff_cluster_step",
]
