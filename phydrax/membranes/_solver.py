#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Species-conservative segmented membrane modules."""

from __future__ import annotations

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class MembraneModuleResult:
    feed_molar_flow_mol_s: Array
    permeate_molar_flow_mol_s: Array
    species_flux_mol_m2_s: Array
    species_balance_residual_mol_s: Array
    stage_cut: Array
    successful: Array


@dataclass(frozen=True, slots=True)
class CrossflowMembraneModule:
    segment_area_m2: Array
    species_permeance_mol_m2_s_pa: Array
    feed_pressure_pa: Array
    permeate_pressure_pa: Array

    @classmethod
    def create(
        cls,
        segment_area_m2: ArrayLike,
        species_permeance_mol_m2_s_pa: ArrayLike,
        feed_pressure_pa: ArrayLike,
        permeate_pressure_pa: ArrayLike,
        /,
    ) -> CrossflowMembraneModule:
        area = np.asarray(segment_area_m2, dtype=np.float64)
        permeance = np.asarray(species_permeance_mol_m2_s_pa, dtype=np.float64)
        feed_pressure = np.asarray(feed_pressure_pa, dtype=np.float64)
        permeate_pressure = np.asarray(permeate_pressure_pa, dtype=np.float64)
        if not all(
            np.all(np.isfinite(value))
            for value in (area, permeance, feed_pressure, permeate_pressure)
        ):
            raise ValueError(
                "Membrane geometry, permeance, and pressures must be finite."
            )
        if area.ndim != 1 or area.size == 0 or np.any(area <= 0):
            raise ValueError("Membrane segment areas must be a positive vector.")
        if permeance.ndim == 1:
            permeance = np.broadcast_to(permeance, (area.size, permeance.size))
        if (
            permeance.ndim != 2
            or permeance.shape[0] != area.size
            or np.any(permeance < 0)
        ):
            raise ValueError(
                "Membrane permeance must be non-negative and segment aligned."
            )
        if feed_pressure.shape != area.shape or permeate_pressure.shape != area.shape:
            raise ValueError("Membrane pressure profiles must align with segments.")
        if np.any(feed_pressure <= 0) or np.any(permeate_pressure < 0):
            raise ValueError("Membrane pressures are outside physical bounds.")
        return cls(
            jnp.asarray(area),
            jnp.asarray(permeance),
            jnp.asarray(feed_pressure),
            jnp.asarray(permeate_pressure),
        )

    def solve(
        self,
        feed_inlet_molar_flow_mol_s: ArrayLike,
        permeate_inlet_molar_flow_mol_s: ArrayLike,
        /,
    ) -> MembraneModuleResult:
        dtype = self.species_permeance_mol_m2_s_pa.dtype
        feed = jnp.asarray(feed_inlet_molar_flow_mol_s, dtype=dtype)
        permeate = jnp.asarray(permeate_inlet_molar_flow_mol_s, dtype=dtype)
        species = self.species_permeance_mol_m2_s_pa.shape[1]
        if feed.shape != (species,) or permeate.shape != (species,):
            raise ValueError("Membrane inlet species flows do not match permeance data.")
        feed = eqx.error_if(
            feed,
            jnp.any(
                ~jnp.isfinite(feed)
                | ~jnp.isfinite(permeate)
                | (feed < 0)
                | (permeate < 0)
            ),
            "Membrane inlet species flows must be finite and non-negative.",
        )
        initial = feed + permeate
        initial_feed, initial_permeate = feed, permeate
        type Carry = tuple[Array, Array]

        def advance(
            carry: Carry, segment: Array
        ) -> tuple[Carry, tuple[Array, Array, Array]]:
            feed, permeate = carry
            feed_total = jnp.sum(feed)
            permeate_total = jnp.sum(permeate)
            feed_fraction = jnp.where(
                feed_total > 0,
                feed / jnp.maximum(feed_total, jnp.finfo(feed.dtype).tiny),
                jnp.zeros_like(feed),
            )
            permeate_fraction = jnp.where(
                permeate_total > 0,
                permeate / jnp.maximum(permeate_total, jnp.finfo(permeate.dtype).tiny),
                jnp.zeros_like(permeate),
            )
            raw_flux = self.species_permeance_mol_m2_s_pa[segment] * (
                self.feed_pressure_pa[segment] * feed_fraction
                - self.permeate_pressure_pa[segment] * permeate_fraction
            )
            raw_transfer = self.segment_area_m2[segment] * raw_flux
            transfer = jnp.where(
                raw_transfer >= 0,
                jnp.minimum(raw_transfer, feed),
                jnp.maximum(raw_transfer, -permeate),
            )
            flux = transfer / self.segment_area_m2[segment]
            feed = feed - transfer
            permeate = permeate + transfer
            return (feed, permeate), (feed, permeate, flux)

        (feed, permeate), (feed_tail, permeate_tail, flux_values) = jax.lax.scan(
            advance,
            (feed, permeate),
            jnp.arange(self.segment_area_m2.size, dtype=jnp.int32),
        )
        feed_values = jnp.concatenate((initial_feed[None, :], feed_tail))
        permeate_values = jnp.concatenate((initial_permeate[None, :], permeate_tail))
        balance = feed + permeate - initial
        transferred_total = jnp.sum(permeate - initial_permeate)
        inlet_feed_total = jnp.sum(initial_feed)
        safe_feed_total = jnp.where(inlet_feed_total > 0, inlet_feed_total, 1.0)
        stage_cut = transferred_total / safe_feed_total
        successful = (
            (inlet_feed_total > 0)
            & jnp.all(jnp.isfinite(feed_values))
            & jnp.all(jnp.isfinite(permeate_values))
            & jnp.all(jnp.isfinite(flux_values))
            & jnp.all(feed_values >= -1e-12)
            & jnp.all(permeate_values >= -1e-12)
            & jnp.all(jnp.isfinite(balance))
            & (jnp.linalg.norm(balance) <= 1e-10)
            & jnp.isfinite(stage_cut)
            & (stage_cut >= 0)
            & (stage_cut <= 1)
        )
        return MembraneModuleResult(
            feed_values,
            permeate_values,
            flux_values,
            balance,
            stage_cut,
            successful,
        )


__all__ = ["CrossflowMembraneModule", "MembraneModuleResult"]
