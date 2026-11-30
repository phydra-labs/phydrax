#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Heterogeneous multi-embodiment robotics worksets over ``ExecutionWorksetPlan``.

A :class:`HeterogeneousArticulatedWorksetPlan` schedules multiple distinct
:class:`PreparedArticulatedPlant` or :class:`PreparedRobotEnvironment` members
(differing in degrees of freedom, contact capacities, step policies, or dtypes)
under one canonical semantic-ID ordering and restartable semantic PRNG
addressing owned by :class:`phydrax._execution_workset.ExecutionWorksetPlan`.

Members with identical :class:`~phydrax._execution_pool.PoolExecutionSignature`
share one signature group, avoiding cross-embodiment recompilation while
preserving strict permutation invariance, semantic RNG invariance, and casewise
failure isolation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._execution_pool import PoolExecutionSignature
from ..._execution_workset import ExecutionWorksetPlan, PreparedExecutionWorksets
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...dynamics._plant import (
    PlantParameters,
    PlantResetResult,
    PlantRuntimeState,
    PlantStepContext,
    PlantStepResult,
)
from ...typing import checked, PRNGKey
from ._articulated_plant import pool_execution_signature, PreparedArticulatedPlant
from ._environment import (
    PreparedRobotEnvironment,
    RobotEnvironmentReset,
    RobotEnvironmentState,
    RobotEnvironmentTransition,
)


type WorksetTarget = PreparedArticulatedPlant | PreparedRobotEnvironment
type WorksetStateValue = PlantRuntimeState | RobotEnvironmentState
type WorksetResetValue = PlantResetResult | RobotEnvironmentReset
type WorksetStepValue = PlantStepResult | RobotEnvironmentTransition


def _validate_semantic_id(value: str, /) -> str:
    identifier = str(value).strip()
    if not identifier:
        raise ValueError("Heterogeneous workset semantic_id must be non-empty.")
    return identifier


def _target_case_ndim(target: WorksetTarget, /) -> int:
    if isinstance(target, PreparedArticulatedPlant):
        return target.plan.case_ndim
    return target.plant.state_schema.case_ndim


def _target_case_shape(target: WorksetTarget, world_count: int, /) -> tuple[int, ...]:
    case_ndim = _target_case_ndim(target)
    if case_ndim == 0:
        if world_count != 1:
            raise ValueError(
                "A scalar target (case_ndim == 0) requires world_count == 1."
            )
        return ()
    if case_ndim == 1:
        return (world_count,)
    raise ValueError(
        "Heterogeneous articulated worksets require targets with case_ndim in (0, 1)."
    )


def _target_dtype_name(target: WorksetTarget, /) -> str:
    if isinstance(target, PreparedArticulatedPlant):
        return str(target.model.articulation.reference_position.dtype)
    leaves = target.plant.state_schema.leaves
    if not leaves:
        return "float64"
    return str(leaves[0].dtype)


def articulated_workset_signature(
    target: WorksetTarget,
    /,
    *,
    backend_id: str = "default",
) -> PoolExecutionSignature:
    """Derive a canonical :class:`PoolExecutionSignature` for one plant or environment."""
    backend = str(backend_id).strip()
    if not backend:
        raise ValueError("backend_id must be non-empty.")
    if isinstance(target, PreparedArticulatedPlant):
        return pool_execution_signature(target, backend_id=backend)
    if isinstance(target, PreparedRobotEnvironment):
        return PoolExecutionSignature(
            topology_id=target.environment_id,
            method_id=target.provenance_id,
            precision_id=_target_dtype_name(target),
            backend_id=backend,
        )
    raise TypeError(
        "target must be PreparedArticulatedPlant or PreparedRobotEnvironment."
    )


@final
class HeterogeneousWorksetMember(StrictModule, NonTrainableState):
    """One named embodiment entry inside a heterogeneous articulated workset."""

    target: WorksetTarget
    signature: PoolExecutionSignature
    semantic_id: str = eqx.field(static=True)
    world_count: int = eqx.field(static=True)
    case_shape: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        semantic_id: str,
        target: WorksetTarget,
        /,
        *,
        world_count: int = 1,
        backend_id: str = "default",
    ) -> None:
        identifier = _validate_semantic_id(semantic_id)
        if not isinstance(target, (PreparedArticulatedPlant, PreparedRobotEnvironment)):
            raise TypeError(
                "target must be PreparedArticulatedPlant or PreparedRobotEnvironment."
            )
        if isinstance(world_count, bool) or not isinstance(world_count, int):
            raise TypeError("world_count must be a positive integer.")
        if world_count < 1:
            raise ValueError("world_count must be a positive integer.")
        shape = _target_case_shape(target, world_count)
        self.target = target
        self.signature = articulated_workset_signature(target, backend_id=backend_id)
        self.semantic_id = identifier
        self.world_count = world_count
        self.case_shape = shape


@final
class HeterogeneousWorksetResetResult(StrictModule):
    """Canonical-order reset outcomes across all heterogeneous workset members."""

    states: tuple[WorksetStateValue, ...]
    results: tuple[WorksetResetValue, ...]
    per_member_successful: tuple[Array, ...]
    all_successful: Array
    semantic_ids: tuple[str, ...] = eqx.field(static=True)
    workset_id: str = eqx.field(static=True)

    def state_for(self, semantic_id: str, /) -> WorksetStateValue:
        return self.states[self.semantic_ids.index(semantic_id)]

    def result_for(self, semantic_id: str, /) -> WorksetResetValue:
        return self.results[self.semantic_ids.index(semantic_id)]


@final
class HeterogeneousWorksetStepResult(StrictModule):
    """Canonical-order step outcomes across all heterogeneous workset members."""

    states: tuple[WorksetStateValue, ...]
    results: tuple[WorksetStepValue, ...]
    per_member_successful: tuple[Array, ...]
    all_successful: Array
    semantic_ids: tuple[str, ...] = eqx.field(static=True)
    workset_id: str = eqx.field(static=True)

    def state_for(self, semantic_id: str, /) -> WorksetStateValue:
        return self.states[self.semantic_ids.index(semantic_id)]

    def result_for(self, semantic_id: str, /) -> WorksetStepValue:
        return self.results[self.semantic_ids.index(semantic_id)]


def _member_keys(semantic_key: PRNGKey, case_shape: tuple[int, ...], /) -> Array:
    if not case_shape:
        return semantic_key
    return jax.random.split(semantic_key, case_shape[0])


def _default_member_parameters(
    target: PreparedArticulatedPlant,
    case_shape: tuple[int, ...],
    /,
) -> PlantParameters:
    if target.plan.parameter_case_ndim == 0 or not case_shape:
        return target.bind_parameters()
    ndim = len(case_shape)
    broadcasted = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, case_shape + jnp.shape(leaf)[ndim:]),
        target.default_parameters,
    )
    return target.bind_parameters(broadcasted)


def _validate_member_parameters(
    target: PreparedArticulatedPlant,
    param: PlantParameters,
    case_shape: tuple[int, ...],
    /,
) -> PlantParameters:
    if not isinstance(param, PlantParameters):
        raise TypeError("Member parameters must be PlantParameters.")
    if param.schema_id != target.parameter_schema.schema_id:
        raise ValueError("Member parameters schema_id does not match target plant.")
    if param.numeric_revision.revision_id != target.numeric_revision.revision_id:
        raise ValueError(
            "Member parameters numeric_revision does not match target plant."
        )
    observed = target.parameter_schema.validate(param.values)
    expected = () if target.plan.parameter_case_ndim == 0 else case_shape
    if observed != expected:
        raise ValueError(
            f"Member parameters case shape {observed} does not match expected {expected}."
        )
    return param


def _reset_member(
    member: HeterogeneousWorksetMember,
    semantic_key: PRNGKey,
    parameters: PlantParameters | None,
    initial_time: ArrayLike,
    /,
) -> tuple[WorksetStateValue, WorksetResetValue, Array]:
    keys = _member_keys(semantic_key, member.case_shape)
    target = member.target
    if isinstance(target, PreparedArticulatedPlant):
        bound = (
            _default_member_parameters(target, member.case_shape)
            if parameters is None
            else parameters
        )
        time_scalar = jnp.asarray(initial_time)
        if not jnp.issubdtype(time_scalar.dtype, jnp.inexact):
            time_scalar = time_scalar.astype(jnp.float32)
        time_value = jnp.broadcast_to(time_scalar, member.case_shape)
        result = target.reset(
            keys,
            bound,
            case_shape=member.case_shape,
            initial_time=time_value,
        )
        return result.accepted_state, result, jnp.all(result.successful)
    if parameters is not None:
        raise ValueError(
            "PreparedRobotEnvironment binds parameters internally; "
            "omit per-member parameters."
        )
    env_result = target.reset(keys, case_shape=member.case_shape)
    return env_result.state, env_result, jnp.all(env_result.successful)


def _concat_trees(trees: Sequence[Any], /) -> Any:
    return jax.tree.map(lambda *leaves: jnp.concatenate(leaves, axis=0), *trees)


def _slice_tree(tree: Any, start: int, stop: int, /) -> Any:
    return jax.tree.map(lambda leaf: leaf[start:stop], tree)


def _same_batched_plant_identity(
    first: PreparedArticulatedPlant,
    other: PreparedArticulatedPlant,
    /,
) -> bool:
    return (
        other.plan.case_ndim == 1
        and other.plant_id == first.plant_id
        and other.semantic_provenance.semantic_id == first.semantic_provenance.semantic_id
        and other.numeric_revision.revision_id == first.numeric_revision.revision_id
        and other.state_schema.schema_id == first.state_schema.schema_id
        and other.parameter_schema.schema_id == first.parameter_schema.schema_id
        and other.plan.geometry_revision == first.plan.geometry_revision
        and other.plan.material_revision == first.plan.material_revision
        and other.plan.parameter_case_ndim == first.plan.parameter_case_ndim
        and other.plan.enable_parameter_overrides == first.plan.enable_parameter_overrides
    )


def _member_batch_inputs_compatible(
    first: PreparedArticulatedPlant,
    member: HeterogeneousWorksetMember,
    state: WorksetStateValue,
    command: Any,
    /,
) -> bool:
    if not isinstance(member.target, PreparedArticulatedPlant):
        return False
    if not _same_batched_plant_identity(first, member.target):
        return False
    if not isinstance(state, PlantRuntimeState):
        return False
    if state.time.shape != (member.world_count,):
        return False
    if (
        state.semantic_provenance_id != first.semantic_provenance.semantic_id
        or state.numeric_revision_id != first.numeric_revision.revision_id
        or state.state_schema_id != first.state_schema.schema_id
        or state.execution_signature_id != first.execution_signature.signature_id
    ):
        return False
    if first.control_schema is None:
        return command is None
    if command is None:
        return False
    leaves = jax.tree.leaves(command)
    return bool(leaves) and all(
        len(jnp.shape(leaf)) >= 1 and jnp.shape(leaf)[0] == member.world_count
        for leaf in leaves
    )


def _can_batch_plant_group(
    members: Sequence[HeterogeneousWorksetMember],
    states: Sequence[WorksetStateValue],
    commands: Sequence[Any],
    params: Sequence[PlantParameters | None],
    /,
) -> bool:
    if len(members) <= 1:
        return False
    first = members[0].target
    if not isinstance(first, PreparedArticulatedPlant) or first.plan.case_ndim != 1:
        return False
    if not all(
        _member_batch_inputs_compatible(first, member, state, command)
        for member, state, command in zip(members, states, commands, strict=True)
    ):
        return False
    if first.plan.parameter_case_ndim == 0:
        return all(param is None for param in params)
    return True


def _step_batched_plant_group(
    members: Sequence[HeterogeneousWorksetMember],
    states: Sequence[WorksetStateValue],
    commands: Sequence[Any],
    params: Sequence[PlantParameters | None],
    step_size: ArrayLike | None,
    /,
) -> list[tuple[WorksetStateValue, WorksetStepValue, Array]]:
    target = members[0].target
    if not isinstance(target, PreparedArticulatedPlant):
        raise TypeError(
            "Batched signature-group stepping requires PreparedArticulatedPlant."
        )
    if step_size is None:
        raise ValueError(
            f"Member {members[0].semantic_id!r} requires step_size for plant stepping."
        )
    if target.plan.parameter_case_ndim == 0:
        bound = target.bind_parameters()
    else:
        resolved_params: list[PlantParameters] = []
        for member, param in zip(members, params, strict=True):
            member_target = member.target
            if not isinstance(member_target, PreparedArticulatedPlant):
                raise TypeError("Batched group members must be PreparedArticulatedPlant.")
            resolved = (
                _default_member_parameters(member_target, member.case_shape)
                if param is None
                else _validate_member_parameters(member_target, param, member.case_shape)
            )
            resolved_params.append(resolved)
        bound = target.bind_parameters(_concat_trees([p.values for p in resolved_params]))
    packed_state = _concat_trees(states)
    packed_command = None if target.control_schema is None else _concat_trees(commands)
    dt = jnp.asarray(step_size, dtype=packed_state.time.dtype)
    context = PlantStepContext(
        packed_state.time, packed_state.time + dt, packed_state.step_index
    )
    packed_result = target.step(context, packed_state, packed_command, bound)
    outputs: list[tuple[WorksetStateValue, WorksetStepValue, Array]] = []
    offset = 0
    for member in members:
        stop = offset + member.world_count
        member_result = _slice_tree(packed_result, offset, stop)
        outputs.append(
            (
                member_result.accepted_state,
                member_result,
                jnp.all(member_result.successful),
            )
        )
        offset = stop
    return outputs


def _step_member(
    member: HeterogeneousWorksetMember,
    state: WorksetStateValue,
    command: Any,
    parameters: PlantParameters | None,
    step_size: ArrayLike | None,
    /,
) -> tuple[WorksetStateValue, WorksetStepValue, Array]:
    target = member.target
    if isinstance(target, PreparedArticulatedPlant):
        if not isinstance(state, PlantRuntimeState):
            raise TypeError(f"Member {member.semantic_id!r} expects PlantRuntimeState.")
        if step_size is None:
            raise ValueError(
                f"Member {member.semantic_id!r} requires step_size for plant stepping."
            )
        dt = jnp.asarray(step_size, dtype=state.time.dtype)
        context = PlantStepContext(state.time, state.time + dt, state.step_index)
        bound = (
            _default_member_parameters(target, member.case_shape)
            if parameters is None
            else parameters
        )
        result = target.step(context, state, command, bound)
        return result.accepted_state, result, jnp.all(result.successful)
    if not isinstance(state, RobotEnvironmentState):
        raise TypeError(f"Member {member.semantic_id!r} expects RobotEnvironmentState.")
    if parameters is not None:
        raise ValueError(
            "PreparedRobotEnvironment binds parameters internally; "
            "omit per-member parameters."
        )
    transition = target.step(state, command)
    return (
        transition.accepted_state,
        transition,
        jnp.all(transition.evidence.accepted),
    )


def _resolve_mapping[T](
    mapping: Mapping[str, T] | None,
    semantic_ids: tuple[str, ...],
    name: str,
    /,
) -> dict[str, T]:
    if mapping is None:
        return {}
    known = set(semantic_ids)
    unknown = sorted(key for key in mapping if key not in known)
    if unknown:
        raise KeyError(f"Unknown semantic_ids in {name}: {unknown}.")
    return dict(mapping)


@final
class HeterogeneousArticulatedWorksetPlan(StrictModule, NonTrainableState):
    """Canonical multi-embodiment plan backed by :class:`ExecutionWorksetPlan`."""

    members: tuple[HeterogeneousWorksetMember, ...]
    workset_plan: ExecutionWorksetPlan
    semantic_ids: tuple[str, ...] = eqx.field(static=True)
    signature_group_ids: tuple[str, ...] = eqx.field(static=True)
    signature_group_members: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        members: Sequence[HeterogeneousWorksetMember],
        /,
        *,
        bucket_capacity: int = 8,
    ) -> None:
        items = tuple(members)
        if not items or not all(
            isinstance(item, HeterogeneousWorksetMember) for item in items
        ):
            raise TypeError(
                "members must be a nonempty sequence of HeterogeneousWorksetMember."
            )
        ordered = tuple(sorted(items, key=lambda item: item.semantic_id))
        semantic_ids = tuple(item.semantic_id for item in ordered)
        signatures = tuple(item.signature for item in ordered)
        workset_plan = ExecutionWorksetPlan(
            semantic_ids,
            signatures,
            bucket_capacity=bucket_capacity,
        )
        groups: dict[str, list[int]] = {}
        for index, item in enumerate(ordered):
            groups.setdefault(item.signature.signature_id, []).append(index)
        group_ids = tuple(sorted(groups))
        group_members = tuple(tuple(groups[sig_id]) for sig_id in group_ids)
        self.members = ordered
        self.workset_plan = workset_plan
        self.semantic_ids = semantic_ids
        self.signature_group_ids = group_ids
        self.signature_group_members = group_members
        self.plan_id = canonical_fingerprint(
            {
                "kind": "heterogeneous-articulated-workset-plan",
                "workset_plan": workset_plan.plan_id,
                "world_counts": [item.world_count for item in ordered],
                "case_shapes": [list(item.case_shape) for item in ordered],
            }
        )

    @property
    def member_count(self) -> int:
        return len(self.members)

    @property
    def signature_group_count(self) -> int:
        return len(self.signature_group_ids)

    @property
    def total_world_count(self) -> int:
        return sum(item.world_count for item in self.members)

    def prepare(self, /) -> PreparedHeterogeneousArticulatedWorkset:
        return PreparedHeterogeneousArticulatedWorkset(self)


@final
class PreparedHeterogeneousArticulatedWorkset(StrictModule, NonTrainableState):
    """Prepared heterogeneous multi-embodiment workset with semantic RNG addressing."""

    plan: HeterogeneousArticulatedWorksetPlan
    prepared_worksets: PreparedExecutionWorksets
    workset_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: HeterogeneousArticulatedWorksetPlan, /) -> None:
        prepared = plan.workset_plan.prepare()
        self.plan = plan
        self.prepared_worksets = prepared
        self.workset_id = canonical_fingerprint(
            {
                "kind": "prepared-heterogeneous-articulated-workset",
                "plan": plan.plan_id,
                "prepared_worksets": prepared.prepared_id,
            }
        )

    @property
    def semantic_ids(self) -> tuple[str, ...]:
        return self.plan.semantic_ids

    @property
    def signature_group_count(self) -> int:
        return self.plan.signature_group_count

    def semantic_keys(
        self,
        root_key: PRNGKey,
        /,
        *,
        restart_counters: Mapping[str, int] | ArrayLike | None = None,
    ) -> tuple[PRNGKey, ...]:
        """Derive per-member restartable keys invariant to sibling embodiments."""
        if restart_counters is None:
            counters = jnp.zeros((self.plan.member_count,), dtype=jnp.int32)
        elif isinstance(restart_counters, Mapping):
            resolved = _resolve_mapping(
                restart_counters, self.semantic_ids, "restart_counters"
            )
            counters = jnp.asarray(
                tuple(int(resolved.get(sid, 0)) for sid in self.semantic_ids),
                dtype=jnp.int32,
            )
        else:
            counters = jnp.asarray(restart_counters, dtype=jnp.int32)
        key_array = self.prepared_worksets.semantic_keys(root_key, counters)
        item_bucket = self.prepared_worksets.item_bucket
        item_slot = self.prepared_worksets.item_slot
        return tuple(
            key_array[item_bucket[index], item_slot[index]]
            for index in range(self.plan.member_count)
        )

    def reset(
        self,
        root_key: PRNGKey,
        /,
        *,
        parameters_by_id: Mapping[str, PlantParameters] | None = None,
        restart_counters: Mapping[str, int] | ArrayLike | None = None,
        initial_time: ArrayLike = 0.0,
    ) -> HeterogeneousWorksetResetResult:
        """Reset every member in canonical signature-group order using semantic keys."""
        params = _resolve_mapping(parameters_by_id, self.semantic_ids, "parameters_by_id")
        keys = self.semantic_keys(root_key, restart_counters=restart_counters)
        states: list[WorksetStateValue | None] = [None] * self.plan.member_count
        results: list[WorksetResetValue | None] = [None] * self.plan.member_count
        member_ok: list[Array | None] = [None] * self.plan.member_count
        for group in self.plan.signature_group_members:
            for index in group:
                member = self.plan.members[index]
                state, result, ok = _reset_member(
                    member,
                    keys[index],
                    params.get(member.semantic_id),
                    initial_time,
                )
                states[index] = state
                results[index] = result
                member_ok[index] = ok
        final_states = tuple(value for value in states if value is not None)
        final_results = tuple(value for value in results if value is not None)
        final_ok = tuple(value for value in member_ok if value is not None)
        all_ok = jnp.all(jnp.stack(final_ok))
        return HeterogeneousWorksetResetResult(
            states=final_states,
            results=final_results,
            per_member_successful=final_ok,
            all_successful=all_ok,
            semantic_ids=self.semantic_ids,
            workset_id=self.workset_id,
        )

    def _normalize_step_states(
        self,
        states: Sequence[WorksetStateValue] | Mapping[str, WorksetStateValue],
        /,
    ) -> tuple[WorksetStateValue, ...]:
        if isinstance(states, Mapping):
            state_map = _resolve_mapping(states, self.semantic_ids, "states")
            if len(state_map) != self.plan.member_count:
                raise ValueError("states mapping must supply every member semantic_id.")
            return tuple(state_map[sid] for sid in self.semantic_ids)
        ordered = tuple(states)
        if len(ordered) != self.plan.member_count:
            raise ValueError("states sequence length must equal member_count.")
        return ordered

    def _step_signature_group(
        self,
        group: tuple[int, ...],
        ordered_states: tuple[WorksetStateValue, ...],
        commands: Mapping[str, Any],
        params: Mapping[str, PlantParameters],
        step_size: ArrayLike | None,
        /,
    ) -> list[tuple[WorksetStateValue, WorksetStepValue, Array]]:
        group_members = [self.plan.members[index] for index in group]
        group_states = [ordered_states[index] for index in group]
        group_commands = [commands.get(m.semantic_id) for m in group_members]
        group_params = [params.get(m.semantic_id) for m in group_members]
        if _can_batch_plant_group(
            group_members, group_states, group_commands, group_params
        ):
            return _step_batched_plant_group(
                group_members, group_states, group_commands, group_params, step_size
            )
        return [
            _step_member(
                member,
                state,
                command,
                param,
                step_size,
            )
            for member, state, command, param in zip(
                group_members, group_states, group_commands, group_params, strict=True
            )
        ]

    def step(
        self,
        states: Sequence[WorksetStateValue] | Mapping[str, WorksetStateValue],
        commands_by_id: Mapping[str, Any] | None = None,
        /,
        *,
        step_size: ArrayLike | None = None,
        parameters_by_id: Mapping[str, PlantParameters] | None = None,
    ) -> HeterogeneousWorksetStepResult:
        """Advance every member grouped by execution signature with casewise isolation."""
        ordered_states = self._normalize_step_states(states)
        commands = _resolve_mapping(commands_by_id, self.semantic_ids, "commands_by_id")
        params = _resolve_mapping(parameters_by_id, self.semantic_ids, "parameters_by_id")
        next_states: list[WorksetStateValue | None] = [None] * self.plan.member_count
        results: list[WorksetStepValue | None] = [None] * self.plan.member_count
        member_ok: list[Array | None] = [None] * self.plan.member_count
        for group in self.plan.signature_group_members:
            outcomes = self._step_signature_group(
                group, ordered_states, commands, params, step_size
            )
            for index, (next_state, result, ok) in zip(group, outcomes, strict=True):
                next_states[index] = next_state
                results[index] = result
                member_ok[index] = ok
        final_states = tuple(value for value in next_states if value is not None)
        final_results = tuple(value for value in results if value is not None)
        final_ok = tuple(value for value in member_ok if value is not None)
        all_ok = jnp.all(jnp.stack(final_ok))
        return HeterogeneousWorksetStepResult(
            states=final_states,
            results=final_results,
            per_member_successful=final_ok,
            all_successful=all_ok,
            semantic_ids=self.semantic_ids,
            workset_id=self.workset_id,
        )


__all__ = [
    "HeterogeneousArticulatedWorksetPlan",
    "HeterogeneousWorksetMember",
    "HeterogeneousWorksetResetResult",
    "HeterogeneousWorksetStepResult",
    "PreparedHeterogeneousArticulatedWorkset",
    "articulated_workset_signature",
]
