#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._geometry_precision import GeometryPrecisionPolicy
from .._precision import PrecisionEvidenceEnvelope
from .._strict import StrictModule
from ..linalg import HermitianPrecisionPolicy
from ..metrix import BuresDensityManifold, FaithfulDensityReport
from ..typing import checked
from ..uq._quantum_tomography import (
    QuantumPOVM,
    QuantumTomographyData,
    tomography_log_likelihood,
)


class QuantumTomographyProblem(StrictModule):
    povm: QuantumPOVM
    data: QuantumTomographyData
    initial_density: Array
    manifold: BuresDensityManifold
    precision: GeometryPrecisionPolicy
    hermitian_precision: HermitianPrecisionPolicy
    problem_id: str = eqx.field(static=True)

    def __init__(
        self,
        povm: QuantumPOVM,
        data: QuantumTomographyData,
        initial_density: ArrayLike,
        /,
        *,
        problem_id: str = "quantum-tomography",
        precision: GeometryPrecisionPolicy | None = None,
        hermitian_precision: HermitianPrecisionPolicy | None = None,
    ) -> None:
        if not isinstance(povm, QuantumPOVM) or not isinstance(
            data, QuantumTomographyData
        ):
            raise TypeError("povm and data must use quantum tomography contracts.")
        precision_ = povm.precision if precision is None else precision
        hermitian_ = (
            povm.hermitian_precision
            if hermitian_precision is None
            else hermitian_precision
        )
        if not isinstance(precision_, GeometryPrecisionPolicy):
            raise TypeError("precision must be a GeometryPrecisionPolicy or None.")
        if not isinstance(hermitian_, HermitianPrecisionPolicy):
            raise TypeError(
                "hermitian_precision must be a HermitianPrecisionPolicy or None."
            )
        if precision_.policy_id != povm.precision.policy_id:
            raise ValueError("Tomography problem precision must match the POVM.")
        if hermitian_.policy_id != povm.hermitian_precision.policy_id:
            raise ValueError("Tomography Hermitian precision must match the POVM.")
        manifold = BuresDensityManifold(
            povm.dimension,
            precision=precision_,
            hermitian_precision=hermitian_,
        )
        density = jnp.asarray(initial_density)
        precision_.validate_coordinates(density)
        if not bool(jax.device_get(manifold.contains(density))):
            raise ValueError("initial_density must be faithful and trace one.")
        if data.counts.shape != (povm.outcome_count,):
            raise ValueError("Data outcomes do not match the POVM.")
        self.povm = povm
        self.data = data
        self.initial_density = density
        self.manifold = manifold
        self.precision = precision_
        self.hermitian_precision = hermitian_
        self.problem_id = str(problem_id)


class QuantumTomographyPolicy(StrictModule):
    iterations: int
    learning_rate: float
    maximum_backtracks: int
    contraction: float
    likelihood_tolerance: float

    def __init__(
        self,
        *,
        iterations: int = 100,
        learning_rate: float = 0.1,
        maximum_backtracks: int = 8,
        contraction: float = 0.5,
        likelihood_tolerance: float = 1e-9,
    ) -> None:
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, int)
            or iterations < 0
            or isinstance(maximum_backtracks, bool)
            or not isinstance(maximum_backtracks, int)
            or maximum_backtracks < 0
        ):
            raise ValueError(
                "Tomography iteration and backtrack capacities must be nonnegative integers."
            )
        rate = float(learning_rate)
        contraction_ = float(contraction)
        tolerance = float(likelihood_tolerance)
        if (
            not isfinite(rate)
            or rate <= 0.0
            or not isfinite(contraction_)
            or not 0.0 < contraction_ < 1.0
            or not isfinite(tolerance)
            or tolerance < 0.0
        ):
            raise ValueError("Tomography line-search policy is invalid.")
        self.iterations = iterations
        self.learning_rate = rate
        self.maximum_backtracks = maximum_backtracks
        self.contraction = contraction_
        self.likelihood_tolerance = tolerance


class QuantumTomographyResult(StrictModule):
    density: Array
    log_likelihood_history: Array
    minimum_eigenvalue_history: Array
    accepted_history: Array
    fidelity_to_initial: Array
    identifiable_rank: Array
    valid: Array
    converged: Array
    precision_evidence: PrecisionEvidenceEnvelope
    hermitian_precision_evidence: PrecisionEvidenceEnvelope
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        density: ArrayLike,
        log_likelihood_history: ArrayLike,
        minimum_eigenvalue_history: ArrayLike,
        accepted_history: ArrayLike,
        fidelity_to_initial: ArrayLike,
        identifiable_rank: ArrayLike,
        /,
        *,
        converged: ArrayLike,
        problem_id: str,
        precision_evidence: PrecisionEvidenceEnvelope,
        hermitian_precision_evidence: PrecisionEvidenceEnvelope,
    ) -> None:
        self.density = jnp.asarray(density)
        self.log_likelihood_history = jnp.asarray(log_likelihood_history)
        self.minimum_eigenvalue_history = jnp.asarray(minimum_eigenvalue_history)
        self.accepted_history = jnp.asarray(accepted_history, dtype=jnp.bool_)
        self.fidelity_to_initial = jnp.asarray(fidelity_to_initial)
        self.identifiable_rank = jnp.asarray(identifiable_rank)
        self.valid = (
            jnp.all(jnp.isfinite(self.density))
            & jnp.all(jnp.isfinite(self.log_likelihood_history))
            & jnp.all(self.minimum_eigenvalue_history > 0.0)
        )
        self.converged = jnp.asarray(converged, dtype=jnp.bool_)
        self.precision_evidence = precision_evidence
        self.hermitian_precision_evidence = hermitian_precision_evidence
        self.problem_id = str(problem_id)


class QuantumTomographyArtifact(StrictModule):
    density: Array
    povm_id: str = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    precision_evidence: PrecisionEvidenceEnvelope
    hermitian_precision_evidence: PrecisionEvidenceEnvelope
    precision_policy_id: str = eqx.field(static=True)
    hermitian_precision_policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        density: ArrayLike,
        /,
        *,
        povm_id: str,
        data_id: str,
        problem_id: str,
        precision_evidence: PrecisionEvidenceEnvelope,
        hermitian_precision_evidence: PrecisionEvidenceEnvelope,
        precision_policy_id: str,
        hermitian_precision_policy_id: str,
    ) -> None:
        self.density = jnp.asarray(density)
        self.povm_id = str(povm_id)
        self.data_id = str(data_id)
        self.problem_id = str(problem_id)
        self.precision_evidence = precision_evidence
        self.hermitian_precision_evidence = hermitian_precision_evidence
        self.precision_policy_id = str(precision_policy_id)
        self.hermitian_precision_policy_id = str(hermitian_precision_policy_id)


def _negative_log_likelihood_cotangent(
    problem: QuantumTomographyProblem, density: Array, /
) -> Array:
    probabilities = problem.precision.accumulation(problem.povm.probabilities(density))
    safe = jnp.maximum(probabilities, jnp.finfo(probabilities.dtype).tiny)
    return -ein.contract(
        "k,kij->ij",
        problem.precision.accumulation(problem.data.counts / safe),
        problem.precision.accumulation(problem.povm.effects),
    )


type _TomographyTrial = tuple[Array, Array, Array, Array]
type _TomographyRun = tuple[Array, Array, Array, Array, Array, Array, Array]


def _tomography_backtrack(
    problem: QuantumTomographyProblem,
    density: Array,
    previous: Array,
    step_sizes: tuple[float, ...],
    /,
) -> tuple[Array, Array, Array]:
    cotangent = _negative_log_likelihood_cotangent(problem, density)
    direction = -problem.manifold.egrad_to_rgrad(density, cotangent)
    steps = jnp.asarray(step_sizes, dtype=direction.real.dtype)

    def search(current: _TomographyTrial) -> Array:
        index, _, _, accepted = current
        return (index < steps.size) & ~accepted

    def trial(current: _TomographyTrial) -> _TomographyTrial:
        index, _, _, _ = current
        candidate = problem.manifold.retract(density, steps[index] * direction)
        result = tomography_log_likelihood(
            problem.povm, problem.data, candidate, precision=problem.precision
        )
        accepted = (
            result.valid
            & (result.log_likelihood >= previous)
            & problem.manifold.contains(candidate)
        )
        return (
            index + 1,
            jnp.where(accepted, candidate, density),
            jnp.where(accepted, result.log_likelihood, previous),
            accepted,
        )

    _, candidate, value, accepted = jax.lax.while_loop(
        search,
        trial,
        (jnp.zeros((), dtype=jnp.int32), density, previous, jnp.asarray(False)),
    )
    return candidate, value, accepted


def solve_quantum_tomography(
    problem: QuantumTomographyProblem,
    /,
    *,
    policy: QuantumTomographyPolicy | None = None,
) -> QuantumTomographyResult:
    if not isinstance(problem, QuantumTomographyProblem):
        raise TypeError("problem must be a QuantumTomographyProblem.")
    policy_ = QuantumTomographyPolicy() if policy is None else policy
    density = problem.precision.output(problem.initial_density)
    # Keep step contractions in Python precision until their one dtype
    # conversion, as in the scalar line search.
    step_sizes = [policy_.learning_rate]
    for _ in range(policy_.maximum_backtracks if policy_.iterations else 0):
        step_sizes.append(step_sizes[-1] * policy_.contraction)
    trial_steps = tuple(step_sizes)
    previous = tomography_log_likelihood(
        problem.povm,
        problem.data,
        density,
        precision=problem.precision,
    ).log_likelihood
    history_shape = (policy_.iterations,)
    empty_dtype = jnp.asarray(0.0).dtype
    initial: _TomographyRun = (
        density,
        previous,
        jnp.zeros((), dtype=jnp.int32),
        jnp.asarray(False),
        jnp.zeros(
            history_shape, dtype=previous.dtype if policy_.iterations else empty_dtype
        ),
        jnp.zeros(
            history_shape,
            dtype=(
                problem.hermitian_precision.decision(0.0).dtype
                if policy_.iterations
                else empty_dtype
            ),
        ),
        jnp.zeros(history_shape, dtype=jnp.bool_),
    )
    tolerance = problem.precision.decision(policy_.likelihood_tolerance)

    def should_iterate(current: _TomographyRun) -> Array:
        _, _, index, converged, *_ = current
        return (index < policy_.iterations) & ~converged

    def iterate(current: _TomographyRun) -> _TomographyRun:
        density, previous, index, _, likelihoods, eigenvalues, accepted = current
        density, value, did_accept = _tomography_backtrack(
            problem, density, previous, trial_steps
        )
        report = FaithfulDensityReport(
            density,
            tolerance=problem.manifold.tolerance,
            precision=problem.hermitian_precision,
        )
        improvement = jnp.where(
            did_accept,
            problem.precision.decision(value - previous),
            problem.precision.decision(0.0),
        )
        return (
            density,
            value,
            index + 1,
            jnp.abs(improvement) <= tolerance,
            likelihoods.at[index].set(value),
            eigenvalues.at[index].set(report.minimum_eigenvalue),
            accepted.at[index].set(did_accept),
        )

    density, _, count, converged, likelihoods, eigenvalues, accepted = (
        jax.lax.while_loop(should_iterate, iterate, initial)
        if policy_.iterations
        else initial
    )
    stop = int(jax.device_get(count)) if policy_.iterations else 0
    from ..metrix import density_fidelity

    return QuantumTomographyResult(
        problem.precision.output(density),
        likelihoods[:stop],
        eigenvalues[:stop],
        accepted[:stop],
        density_fidelity(problem.initial_density, density),
        problem.povm.identifiability_rank(),
        converged=converged,
        problem_id=problem.problem_id,
        precision_evidence=problem.precision.evidence_for(problem.initial_density),
        hermitian_precision_evidence=problem.hermitian_precision.evidence_for(
            problem.initial_density
        ),
    )


def freeze_quantum_tomography(
    result: QuantumTomographyResult,
    problem: QuantumTomographyProblem,
    /,
) -> QuantumTomographyArtifact:
    return QuantumTomographyArtifact(
        result.density,
        povm_id=problem.povm.povm_id,
        data_id=problem.data.data_id,
        problem_id=problem.problem_id,
        precision_evidence=result.precision_evidence,
        hermitian_precision_evidence=result.hermitian_precision_evidence,
        precision_policy_id=problem.precision.policy_id,
        hermitian_precision_policy_id=problem.hermitian_precision.policy_id,
    )


__all__ = [
    "QuantumTomographyArtifact",
    "QuantumTomographyPolicy",
    "QuantumTomographyProblem",
    "QuantumTomographyResult",
    "freeze_quantum_tomography",
    "solve_quantum_tomography",
]
