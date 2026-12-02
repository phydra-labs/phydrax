#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._strict import StrictModule
from ..ein import contract
from ..linalg import HermitianSpectrum


class CombLegSpec(StrictModule):
    system_dimension: int = eqx.field(static=True)
    memory_dimension: int = eqx.field(static=True)
    slot_count: int = eqx.field(static=True)
    vectorization: str = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        system_dimension: int,
        memory_dimension: int,
        slot_count: int,
        /,
        *,
        vectorization: str = "column",
        spec_id: str = "causal-process",
    ) -> None:
        if min(system_dimension, memory_dimension, slot_count) < 1:
            raise ValueError("Process dimensions and slot count must be positive.")
        if vectorization != "column":
            raise ValueError("Only column vectorization is currently supported.")
        self.system_dimension = int(system_dimension)
        self.memory_dimension = int(memory_dimension)
        self.slot_count = int(slot_count)
        self.vectorization = vectorization
        self.spec_id = str(spec_id)


class QuantumInstrument(StrictModule):
    kraus: Array
    outcome_active: Array
    kraus_active: Array
    completeness_residual: Array
    valid: Array
    instrument_id: str = eqx.field(static=True)

    def __init__(
        self,
        kraus: ArrayLike,
        outcome_active: ArrayLike,
        kraus_active: ArrayLike,
        /,
        *,
        instrument_id: str,
    ) -> None:
        values = jnp.asarray(kraus)
        outcomes = jnp.asarray(outcome_active, dtype=jnp.bool_)
        active = jnp.asarray(kraus_active, dtype=jnp.bool_)
        if values.ndim != 4 or values.shape[-2] != values.shape[-1]:
            raise ValueError("Instrument Kraus array requires (outcome,kraus,d,d).")
        if outcomes.shape != values.shape[:1] or active.shape != values.shape[:2]:
            raise ValueError("Instrument masks do not match Kraus capacities.")
        dimension = values.shape[-1]
        total = jnp.zeros((dimension, dimension), dtype=values.dtype)

        def accumulate(carry: Array, row: tuple[Array, Array]) -> tuple[Array, None]:
            operator, used = row
            updated = carry + jnp.where(used, jnp.conj(operator.T) @ operator, 0.0)
            return updated, None

        total, _ = jax.lax.scan(
            accumulate,
            total,
            (
                values.reshape(-1, dimension, dimension),
                (outcomes[:, None] & active).reshape(-1),
            ),
        )
        residual = jnp.max(jnp.abs(total - jnp.eye(dimension, dtype=values.dtype)))
        self.kraus = values
        self.outcome_active = outcomes
        self.kraus_active = active
        self.completeness_residual = residual
        used = (outcomes[:, None] & active)[:, :, None, None]
        self.valid = jnp.all(~used | jnp.isfinite(values)) & (residual <= 1e-8)
        self.instrument_id = str(instrument_id)

    @property
    def dimension(self) -> int:
        return self.kraus.shape[-1]


class CausalProcessStatus(IntEnum):
    SUCCESS = 0
    ZERO_PROBABILITY = 1
    NONFINITE = 2


class CausalProcessResult(StrictModule):
    final_system_state: Array
    probability: Array
    valid: Array
    status: Array
    process_id: str = eqx.field(static=True)

    def __init__(
        self,
        final_system_state: ArrayLike,
        probability: ArrayLike,
        valid: ArrayLike,
        status: ArrayLike,
        /,
        *,
        process_id: str,
    ) -> None:
        self.final_system_state = jnp.asarray(final_system_state)
        self.probability = jnp.asarray(probability)
        self.valid = jnp.asarray(valid, dtype=jnp.bool_)
        self.status = jnp.asarray(status, dtype=jnp.int32)
        self.process_id = str(process_id)


class CausalProcessTensor(StrictModule):
    spec: CombLegSpec
    initial_state: Array
    channel_kraus: tuple[Array, ...]
    channel_completeness_residuals: Array
    valid: Array
    process_id: str = eqx.field(static=True)

    def __init__(
        self,
        spec: CombLegSpec,
        initial_state: ArrayLike,
        channel_kraus: Sequence[ArrayLike],
        /,
        *,
        process_id: str,
    ) -> None:
        state = jnp.asarray(initial_state)
        composite = spec.system_dimension * spec.memory_dimension
        if state.shape != (composite, composite):
            raise ValueError("Initial system-memory state shape is invalid.")
        channels = tuple(jnp.asarray(values) for values in channel_kraus)
        if len(channels) != spec.slot_count or any(
            values.ndim != 3 or values.shape[1:] != (composite, composite)
            for values in channels
        ):
            raise ValueError("One composite Kraus channel is required per process slot.")
        residuals = []
        for values in channels:
            total = sum(jnp.conj(operator.T) @ operator for operator in values)
            residuals.append(
                jnp.max(jnp.abs(total - jnp.eye(composite, dtype=values.dtype)))
            )
        trace_residual = jnp.abs(jnp.trace(state) - 1.0)
        hermiticity_residual = jnp.max(jnp.abs(state - jnp.conj(state.T)))
        spectrum = HermitianSpectrum(0.5 * state + 0.5 * jnp.conj(state.T))
        minimum = spectrum.minimum_eigenvalue
        self.spec = spec
        self.initial_state = state
        self.channel_kraus = channels
        self.channel_completeness_residuals = jnp.stack(residuals)
        self.valid = (
            spectrum.valid
            & jnp.all(jnp.isfinite(state))
            & jnp.all(self.channel_completeness_residuals <= 1e-8)
            & (trace_residual <= 1e-8)
            & (hermiticity_residual <= 1e-8)
            & (minimum >= -1e-8)
        )
        self.process_id = str(process_id)

    def contract(
        self,
        instruments: Sequence[QuantumInstrument],
        outcomes: Sequence[int],
        /,
    ) -> CausalProcessResult:
        operations = tuple(instruments)
        selected = tuple(outcomes)
        if (
            len(operations) != self.spec.slot_count
            or len(selected) != self.spec.slot_count
        ):
            raise ValueError("One instrument outcome is required per process slot.")
        state = self.initial_state
        system = self.spec.system_dimension
        memory = self.spec.memory_dimension
        valid = self.valid
        for slot, (instrument, outcome) in enumerate(
            zip(operations, selected, strict=True)
        ):
            if (
                instrument.dimension != system
                or not 0 <= outcome < instrument.kraus.shape[0]
                or not bool(instrument.outcome_active[outcome])
            ):
                raise ValueError(
                    "Instrument outcome is incompatible or inactive for the process."
                )
            updated = jnp.zeros_like(state)
            tensor = state.reshape(system, memory, system, memory)

            def apply_kraus(
                accumulator: Array, row: tuple[Array, Array]
            ) -> tuple[Array, None]:
                local, active = row
                left = contract("ai,imjn->amjn", local, tensor)
                transformed = contract("amjn,bj->ambn", left, jnp.conj(local))
                return accumulator + jnp.where(
                    active, transformed.reshape(state.shape), 0.0
                ), None

            updated, _ = jax.lax.scan(
                apply_kraus,
                updated,
                (instrument.kraus[outcome], instrument.kraus_active[outcome]),
            )

            def evolve(carry: Array, operator: Array) -> tuple[Array, None]:
                return carry + operator @ updated @ jnp.conj(operator.T), None

            state, _ = jax.lax.scan(
                evolve, jnp.zeros_like(updated), self.channel_kraus[slot]
            )
            valid = valid & instrument.valid & jnp.all(jnp.isfinite(state))
        probability = jnp.real(jnp.trace(state))
        tensor = state.reshape((system, memory, system, memory))
        reduced = jnp.trace(tensor, axis1=1, axis2=3)
        positive_probability = jnp.isfinite(probability) & (probability > 0.0)
        normalized = jnp.where(
            positive_probability,
            reduced / jnp.where(positive_probability, probability, 1.0),
            jnp.zeros_like(reduced),
        )
        finite = jnp.all(jnp.isfinite(reduced)) & jnp.all(jnp.isfinite(normalized))
        valid = valid & finite & positive_probability
        status = jnp.where(
            ~finite,
            int(CausalProcessStatus.NONFINITE),
            jnp.where(
                ~positive_probability,
                int(CausalProcessStatus.ZERO_PROBABILITY),
                int(CausalProcessStatus.SUCCESS),
            ),
        )
        return CausalProcessResult(
            normalized,
            probability,
            valid,
            status,
            process_id=self.process_id,
        )


__all__ = [
    "CausalProcessResult",
    "CausalProcessStatus",
    "CausalProcessTensor",
    "CombLegSpec",
    "QuantumInstrument",
]
