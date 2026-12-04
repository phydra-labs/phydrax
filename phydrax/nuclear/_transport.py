#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded multigroup slab S_N transport, criticality, and Bateman depletion."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from numpy.polynomial.legendre import leggauss

from .._fingerprint import canonical_fingerprint
from ..ein import contract
from ..linalg import ArraySpace, DenseLinearOperator, matrix_exponential_action
from ..qualification import CapabilityProfile, SupportTuple


type _SweepFactors = tuple[Array, Array, Array, Array]
type _FixedSourceState = tuple[Array, Array, Array, Array]
type _CriticalityState = tuple[Array, Array, Array, Array, Array]


@dataclass(frozen=True, slots=True)
class SNTransportResult:
    scalar_flux: Array
    angular_flux: Array
    iterations: int
    residual_norm: Array
    converged: Array
    multiplication_factor: Array


class SlabSNTransportPlan:
    """Cellwise-constant multigroup 1D slab transport with vacuum boundaries."""

    def __init__(
        self,
        cell_widths: ArrayLike,
        total_cross_section: ArrayLike,
        scattering_cross_section: ArrayLike,
        /,
        *,
        ordinates: int = 8,
        maximum_iterations: int = 512,
        relative_tolerance: float = 1.0e-9,
    ) -> None:
        widths = np.asarray(cell_widths, dtype=np.float64)
        total = np.asarray(total_cross_section, dtype=np.float64)
        scatter = np.asarray(scattering_cross_section, dtype=np.float64)
        if (
            widths.ndim != 1
            or widths.size == 0
            or np.any(~np.isfinite(widths))
            or np.any(widths <= 0.0)
        ):
            raise ValueError("Transport cell widths must be a finite positive vector.")
        if (
            total.ndim != 2
            or total.shape[0] != widths.size
            or np.any(~np.isfinite(total))
            or np.any(total <= 0.0)
        ):
            raise ValueError(
                "Total cross sections must have shape (cell, group) and be finite positive."
            )
        groups = total.shape[1]
        if (
            scatter.shape != (widths.size, groups, groups)
            or np.any(~np.isfinite(scatter))
            or np.any(scatter < 0.0)
        ):
            raise ValueError(
                "Scattering cross sections must have finite nonnegative shape (cell, to, from)."
            )
        tolerance = 512.0 * np.finfo(np.float64).eps * np.maximum(total, 1.0)
        if np.any(np.sum(scatter, axis=1) > total + tolerance):
            raise ValueError("Scattering removal cannot exceed total cross section.")
        if isinstance(ordinates, bool) or not isinstance(ordinates, Integral):
            raise TypeError("ordinates must be an integer.")
        count = int(ordinates)
        if count < 2 or count % 2:
            raise ValueError("S_N ordinate count must be positive and even.")
        if (
            isinstance(maximum_iterations, bool)
            or not isinstance(maximum_iterations, Integral)
            or int(maximum_iterations) < 1
        ):
            raise ValueError("maximum_iterations must be a positive integer.")
        relative_tolerance_ = float(relative_tolerance)
        if not np.isfinite(relative_tolerance_) or relative_tolerance_ <= 0.0:
            raise ValueError("relative_tolerance must be finite and positive.")
        directions, weights = leggauss(count)
        self.cell_widths = jnp.asarray(widths)
        self.total_cross_section = jnp.asarray(total)
        self.scattering_cross_section = jnp.asarray(scatter)
        self.directions = jnp.asarray(directions)
        self.weights = jnp.asarray(weights)
        self.maximum_iterations = int(maximum_iterations)
        self.relative_tolerance = relative_tolerance_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "slab-sn-transport",
                "cell_widths": widths.tolist(),
                "total_cross_section": total.tolist(),
                "scattering_cross_section": scatter.tolist(),
                "ordinates": count,
                "maximum_iterations": self.maximum_iterations,
                "relative_tolerance": self.relative_tolerance,
            }
        )

    def _sweep_factors(self) -> _SweepFactors:
        half = self.directions.size // 2
        cell_optical = self.total_cross_section * self.cell_widths[:, None]
        neg_abs = jnp.abs(self.directions[:half])
        pos_abs = jnp.abs(self.directions[half:])

        def direction_factors(abs_dirs: Array) -> tuple[Array, Array]:
            optical = cell_optical[:, None, :] / abs_dirs[None, :, None]
            attenuation = jnp.exp(-optical)
            safe_optical = jnp.where(
                optical > 1.0e-12, optical, jnp.asarray(1.0, dtype=optical.dtype)
            )
            average_factor = jnp.where(
                optical > 1.0e-12,
                (1.0 - attenuation) / safe_optical,
                1.0 - 0.5 * optical,
            )
            return attenuation, average_factor

        neg_att, neg_avg = direction_factors(neg_abs)
        pos_att, pos_avg = direction_factors(pos_abs)
        return neg_att, neg_avg, pos_att, pos_avg

    def _sweep_with_factors(
        self,
        isotropic_source: Array,
        left: Array,
        right: Array,
        factors: _SweepFactors,
    ) -> tuple[Array, Array]:
        neg_att, neg_avg, pos_att, pos_avg = factors
        half = self.directions.size // 2
        groups = isotropic_source.shape[1]
        equilibrium = (isotropic_source / self.total_cross_section)[:, None, :]

        def step(
            incoming: Array,
            cell_data: tuple[Array, Array, Array],
        ) -> tuple[Array, Array]:
            att_cell, avg_factor_cell, eq_cell = cell_data
            delta = incoming - eq_cell
            average = eq_cell + delta * avg_factor_cell
            outgoing = eq_cell + delta * att_cell
            return outgoing, average

        _, neg_angular = jax.lax.scan(
            step,
            jnp.broadcast_to(right[None, :], (half, groups)),
            (neg_att, neg_avg, equilibrium),
            reverse=True,
        )
        _, pos_angular = jax.lax.scan(
            step,
            jnp.broadcast_to(left[None, :], (half, groups)),
            (pos_att, pos_avg, equilibrium),
            reverse=False,
        )
        angular = jnp.swapaxes(jnp.concatenate((neg_angular, pos_angular), axis=1), 0, 1)
        scalar = contract("d,dcg->cg", self.weights, angular, backend="jax")
        return scalar, angular

    def _sweep(
        self, isotropic_source: Array, left: Array, right: Array
    ) -> tuple[Array, Array]:
        return self._sweep_with_factors(
            isotropic_source, left, right, self._sweep_factors()
        )

    def solve_fixed_source(
        self,
        external_source: ArrayLike,
        /,
        *,
        left_boundary: ArrayLike | None = None,
        right_boundary: ArrayLike | None = None,
    ) -> SNTransportResult:
        source_host = np.asarray(external_source)
        if source_host.shape != self.total_cross_section.shape:
            raise ValueError("External source must have shape (cell, group).")
        if np.any(~np.isfinite(source_host)) or np.any(source_host < 0.0):
            raise ValueError("External source must be finite and nonnegative.")
        work_dtype = self.total_cross_section.dtype
        source = jnp.asarray(source_host, dtype=work_dtype)
        groups = source.shape[1]
        left_host = (
            np.zeros((groups,), dtype=source_host.dtype)
            if left_boundary is None
            else np.asarray(left_boundary)
        )
        right_host = (
            np.zeros((groups,), dtype=source_host.dtype)
            if right_boundary is None
            else np.asarray(right_boundary)
        )
        if left_host.shape != (groups,) or right_host.shape != (groups,):
            raise ValueError("Boundary inflows must have exact shape (group,).")
        if (
            np.any(~np.isfinite(left_host))
            or np.any(left_host < 0.0)
            or np.any(~np.isfinite(right_host))
            or np.any(right_host < 0.0)
        ):
            raise ValueError("Boundary inflows must be finite and nonnegative.")
        left = jnp.asarray(left_host, dtype=work_dtype)
        right = jnp.asarray(right_host, dtype=work_dtype)
        factors = self._sweep_factors()
        tolerance = jnp.asarray(self.relative_tolerance, dtype=work_dtype)
        min_denom = jnp.asarray(1.0e-30, dtype=work_dtype)
        max_iters = jnp.asarray(self.maximum_iterations, dtype=jnp.int32)

        def cond_fn(state: _FixedSourceState) -> Array:
            _, _, current_residual, current_iterations = state
            return (current_iterations < max_iters) & ~(current_residual <= tolerance)

        def body_fn(state: _FixedSourceState) -> _FixedSourceState:
            current_scalar, _, _, current_iterations = state
            scattering = contract(
                "cij,cj->ci", self.scattering_cross_section, current_scalar, backend="jax"
            )
            next_scalar, next_angular = self._sweep_with_factors(
                0.5 * (source + scattering), left, right, factors
            )
            next_residual = jnp.linalg.norm(next_scalar - current_scalar) / jnp.maximum(
                jnp.linalg.norm(next_scalar), min_denom
            )
            return next_scalar, next_angular, next_residual, current_iterations + 1

        initial_state: _FixedSourceState = (
            jnp.ones_like(source),
            jnp.zeros((self.directions.size, *source.shape), dtype=work_dtype),
            jnp.asarray(jnp.inf, dtype=work_dtype),
            jnp.asarray(0, dtype=jnp.int32),
        )
        scalar, angular, residual, iterations = jax.lax.while_loop(
            cond_fn, body_fn, initial_state
        )
        converged = jnp.isfinite(residual) & (residual <= tolerance)
        return SNTransportResult(
            scalar,
            angular,
            int(iterations),
            residual,
            converged,
            jnp.asarray(jnp.nan, dtype=work_dtype),
        )

    def solve_criticality(
        self,
        nu_fission_cross_section: ArrayLike,
        spectrum: ArrayLike,
        /,
        *,
        initial_factor: float = 1.0,
    ) -> SNTransportResult:
        nu_fission_host = np.asarray(nu_fission_cross_section)
        chi_host = np.asarray(spectrum)
        if nu_fission_host.shape != self.total_cross_section.shape or chi_host.shape != (
            nu_fission_host.shape[1],
        ):
            raise ValueError("Criticality data do not match transport groups.")
        if (
            np.any(~np.isfinite(nu_fission_host))
            or np.any(nu_fission_host < 0.0)
            or not np.any(nu_fission_host > 0.0)
        ):
            raise ValueError(
                "Fission cross sections must be finite, nonnegative, and productive."
            )
        if (
            np.any(~np.isfinite(chi_host))
            or np.any(chi_host < 0.0)
            or not np.isclose(np.sum(chi_host), 1.0, rtol=1.0e-10, atol=1.0e-12)
        ):
            raise ValueError(
                "Fission spectrum must be finite, nonnegative, and normalized."
            )
        factor_host = float(initial_factor)
        if not np.isfinite(factor_host) or factor_host <= 0.0:
            raise ValueError("initial_factor must be finite and positive.")
        work_dtype = self.total_cross_section.dtype
        nu_fission = jnp.asarray(nu_fission_host, dtype=work_dtype)
        chi = jnp.asarray(chi_host, dtype=work_dtype)
        zero = jnp.zeros((chi.size,), dtype=work_dtype)
        factors = self._sweep_factors()
        tolerance = jnp.asarray(self.relative_tolerance, dtype=work_dtype)
        min_denom = jnp.asarray(1.0e-30, dtype=work_dtype)
        max_iters = jnp.asarray(self.maximum_iterations, dtype=jnp.int32)

        def cond_fn(state: _CriticalityState) -> Array:
            _, _, _, current_residual, current_iterations = state
            return (current_iterations < max_iters) & ~(current_residual <= tolerance)

        def body_fn(state: _CriticalityState) -> _CriticalityState:
            current_scalar, _, current_factor, _, current_iterations = state
            production = jnp.sum(nu_fission * current_scalar, axis=1)
            fission_source = production[:, None] * chi[None, :] / current_factor
            scattering = contract(
                "cij,cj->ci", self.scattering_cross_section, current_scalar, backend="jax"
            )
            next_scalar, next_angular = self._sweep_with_factors(
                0.5 * (scattering + fission_source), zero, zero, factors
            )
            next_production = jnp.sum(
                self.cell_widths[:, None] * nu_fission * next_scalar
            )
            previous_production = jnp.sum(
                self.cell_widths[:, None] * nu_fission * current_scalar
            )
            next_factor = current_factor * next_production / previous_production
            flux_error = jnp.linalg.norm(next_scalar - current_scalar) / jnp.maximum(
                jnp.linalg.norm(next_scalar), min_denom
            )
            factor_error = jnp.abs(next_factor - current_factor) / jnp.maximum(
                jnp.abs(next_factor), min_denom
            )
            next_residual = jnp.maximum(flux_error, factor_error)
            normalized_scalar = next_scalar / jnp.maximum(next_production, min_denom)
            return (
                normalized_scalar,
                next_angular,
                next_factor,
                next_residual,
                current_iterations + 1,
            )

        initial_state: _CriticalityState = (
            jnp.ones_like(nu_fission),
            jnp.zeros((self.directions.size, *nu_fission.shape), dtype=work_dtype),
            jnp.asarray(factor_host, dtype=work_dtype),
            jnp.asarray(jnp.inf, dtype=work_dtype),
            jnp.asarray(0, dtype=jnp.int32),
        )
        scalar, angular, factor, residual, iterations = jax.lax.while_loop(
            cond_fn, body_fn, initial_state
        )
        return SNTransportResult(
            scalar,
            angular,
            int(iterations),
            residual,
            jnp.isfinite(residual) & (residual <= tolerance),
            factor,
        )


@dataclass(frozen=True, slots=True)
class DepletionResult:
    inventory: Array
    total_inventory: Array
    nonnegative: Array
    conservation_defect: Array
    plan_id: str


class BatemanDepletionPlan:
    """Linear nuclide inventory evolution with a native matrix-exponential action."""

    def __init__(
        self,
        transition_matrix: ArrayLike,
        /,
        *,
        conserved_weights: ArrayLike | None = None,
    ) -> None:
        matrix = np.asarray(transition_matrix, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
            raise ValueError("Depletion transition matrix must be non-empty and square.")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Depletion transition matrix must be finite.")
        off_diagonal = matrix - np.diag(np.diag(matrix))
        if np.any(off_diagonal < 0.0) or np.any(np.diag(matrix) > 0.0):
            raise ValueError(
                "Depletion matrix must have nonnegative production and nonpositive loss."
            )
        weights = (
            np.ones((matrix.shape[0],))
            if conserved_weights is None
            else np.asarray(conserved_weights, dtype=np.float64)
        )
        if (
            weights.shape != (matrix.shape[0],)
            or np.any(~np.isfinite(weights))
            or np.any(weights <= 0.0)
        ):
            raise ValueError(
                "conserved_weights must be finite, positive, and match nuclides."
            )
        conservation_scale = np.maximum(
            1.0, np.linalg.norm(weights) * np.linalg.norm(matrix)
        )
        if not np.allclose(
            weights @ matrix,
            0.0,
            rtol=0.0,
            atol=512.0 * np.finfo(np.float64).eps * conservation_scale,
        ):
            raise ValueError("conserved_weights must be a left null vector.")
        self.transition_matrix = jnp.asarray(matrix)
        self.conserved_weights = jnp.asarray(weights)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "bateman-depletion",
                "matrix": matrix.tolist(),
                "weights": weights.tolist(),
            }
        )

    def evolve(self, inventory: ArrayLike, duration_s: ArrayLike, /) -> DepletionResult:
        initial_host = np.asarray(inventory)
        duration_host = np.asarray(duration_s)
        if (
            initial_host.shape != self.conserved_weights.shape
            or np.any(~np.isfinite(initial_host))
            or np.any(initial_host < 0.0)
        ):
            raise ValueError(
                "Initial depletion inventory must be finite, nonnegative, and aligned."
            )
        if (
            duration_host.shape != ()
            or not np.isfinite(duration_host)
            or float(duration_host) <= 0.0
        ):
            raise ValueError("duration_s must be a finite positive scalar.")
        initial = jnp.asarray(initial_host)
        space = ArraySpace(initial.shape, dtype=initial.dtype)
        operator = DenseLinearOperator(
            self.transition_matrix,
            source=space,
            target=space,
        )
        evolved = matrix_exponential_action(
            operator, initial, jnp.asarray(duration_host)
        ).value
        total = self.conserved_weights @ evolved
        initial_total = self.conserved_weights @ initial
        defect = jnp.abs(total - initial_total) / jnp.maximum(
            jnp.abs(initial_total), 1.0e-30
        )
        return DepletionResult(
            evolved,
            total,
            jnp.all(evolved >= -1.0e-12),
            defect,
            self.plan_id,
        )


def decay_heat_w(
    inventory: ArrayLike,
    decay_constants_s_inv: ArrayLike,
    recoverable_energy_j: ArrayLike,
    /,
) -> Array:
    inventory_ = jnp.asarray(inventory)
    decay = jnp.asarray(decay_constants_s_inv)
    energy = jnp.asarray(recoverable_energy_j)
    if inventory_.shape != decay.shape or inventory_.shape != energy.shape:
        raise ValueError("Decay heat arrays must align.")
    if (
        np.any(~np.isfinite(np.asarray(inventory_)))
        or np.any(np.asarray(inventory_) < 0.0)
        or np.any(~np.isfinite(np.asarray(decay)))
        or np.any(np.asarray(decay) < 0.0)
        or np.any(~np.isfinite(np.asarray(energy)))
        or np.any(np.asarray(energy) < 0.0)
    ):
        raise ValueError("Decay heat inputs must be finite and nonnegative.")
    return jnp.sum(inventory_ * decay * energy)


def nuclear_transport_candidate_profiles() -> tuple[CapabilityProfile, ...]:
    """Return exact unreleased transport and depletion candidate profiles."""

    specifications = (
        (
            "nuclear.transport.slab-sn-multigroup",
            {
                "geometry": "one-dimensional-slab",
                "angular": "gauss-legendre-sn",
                "energy": "multigroup",
                "boundary": "vacuum-or-prescribed-inflow",
            },
        ),
        (
            "nuclear.depletion.linear-bateman",
            {
                "inventory": "finite-nuclide-vector",
                "evolution": "matrix-exponential-action",
                "production": "linear-transition-matrix",
            },
        ),
    )
    gates = (
        "analytic-control",
        "balance",
        "refinement",
        "reference-comparison",
        "resource-envelope",
    )
    return tuple(
        CapabilityProfile(
            f"{capability}.profile",
            "phydrax",
            "candidate",
            (SupportTuple(capability, attributes),),
            required_gates=gates,
        )
        for capability, attributes in specifications
    )


__all__ = [
    "nuclear_transport_candidate_profiles",
    "BatemanDepletionPlan",
    "DepletionResult",
    "SNTransportResult",
    "SlabSNTransportPlan",
    "decay_heat_w",
]
