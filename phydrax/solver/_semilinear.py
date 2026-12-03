#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import ceil, isfinite
from typing import Literal, TypeAlias

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._fingerprint import canonical_fingerprint
from ..discretization import (
    DiscretizationBundle,
    DiscretizationKey,
    DiscretizationRecord,
    DiscretizationRole,
)
from ..linalg import (
    AbstractLinearOperator,
    ArraySpace,
    matrix_exponential_phi_combination_action,
    MatrixFunctionPolicy,
    TaylorExponentialPolicy,
)
from ..stochastic._spatial_noise import SpatialNoiseBasis
from ..stochastic._wiener import WienerRealization
from ..typing import parse
from ._differential import DifferentialProblem, DifferentialSolution
from ._semilinear_drift import SemilinearDrift
from ._spde import _ConstantBasisDiffusion, _ValidatedVectorField, SemidiscreteSPDE
from ._temporal_adjoint import AbstractTemporalAdjoint
from ._temporal_controllers import AbstractDifferentialStepController
from ._temporal_solvers import AbstractTemporalSolver


SemilinearFallback: TypeAlias = Literal["native", "error"]
SemilinearSPDEScheme: TypeAlias = Literal[
    "auto",
    "exponential_euler",
    "exponential_milstein",
]
_ResolvedSemilinearSPDEScheme: TypeAlias = Literal[
    "exact_additive",
    "exponential_euler",
    "exponential_milstein",
]
_SemilinearScanCarry: TypeAlias = tuple[Array, Array, Array]
_SemilinearScanItem: TypeAlias = tuple[Array, Array, Array]
type _ExactAdditiveModes = tuple[SpatialNoiseBasis, Array]
type _SemilinearSpecialization = tuple[
    SemilinearDrift, _ResolvedSemilinearSPDEScheme, _ExactAdditiveModes | None
]


def _semilinear_solution_bundle(
    spde: SemidiscreteSPDE,
    realization: WienerRealization | None,
    num_steps: int,
    scheme: str,
    /,
) -> DiscretizationBundle:
    records = list(spde.discretization_bundle.records)
    temporal_key = DiscretizationKey(
        "spde_internal_time",
        DiscretizationRole.TEMPORAL,
        domain_labels=("time",),
    )
    records.append(
        DiscretizationRecord(
            temporal_key,
            "fixed-step-temporal-mesh",
            canonical_fingerprint(
                {
                    "kind": "semilinear-spde-time",
                    "problem": spde.discretization_bundle.bundle_id,
                    "num_steps": int(num_steps),
                    "scheme": str(scheme),
                }
            ),
        )
    )
    coupling_ids = list(spde.discretization_bundle.stochastic_coupling_ids)
    if realization is not None:
        driver_key = DiscretizationKey(
            "wiener_driver",
            DiscretizationRole.DRIVER,
            domain_labels=("time",),
        )
        records.append(
            DiscretizationRecord(
                driver_key,
                "wiener-realization",
                realization.realization_id,
                dependency_key_ids=(temporal_key.key_id,),
                realization_id=realization.realization_id,
            )
        )
        if realization.coupling_id is not None:
            coupling_ids.append(realization.coupling_id)
        if realization.sample_shape:
            ensemble_key = DiscretizationKey(
                "path_ensemble",
                DiscretizationRole.ENSEMBLE,
            )
            records.append(
                DiscretizationRecord(
                    ensemble_key,
                    "stochastic-path-ensemble",
                    canonical_fingerprint(
                        {
                            "kind": "path-ensemble",
                            "realization": realization.realization_id,
                            "sample_shape": list(realization.sample_shape),
                        }
                    ),
                    dependency_key_ids=(driver_key.key_id,),
                    realization_id=realization.realization_id,
                )
            )
    return DiscretizationBundle(
        records,
        transfers=spde.discretization_bundle.transfers,
        stochastic_coupling_ids=tuple(dict.fromkeys(coupling_ids)),
    )


def _stochastic_convolution_time_factor(
    linear_eigenvalues: Array,
    step: Array,
    /,
) -> Array:
    values = jnp.asarray(linear_eigenvalues)
    h = jnp.asarray(step, dtype=values.dtype)
    threshold = jnp.sqrt(jnp.finfo(values.dtype).eps)
    safe = jnp.where(jnp.abs(values) > threshold, values, 1.0)
    quotient = jnp.expm1(2.0 * values * h) / (2.0 * safe)
    series = h + values * h**2 + (2.0 / 3.0) * values**2 * h**3
    return jnp.where(jnp.abs(values) > threshold, quotient, series)


def exact_modal_stochastic_convolution(
    noise_basis: SpatialNoiseBasis,
    linear_eigenvalues: ArrayLike,
    step: ArrayLike,
    standard_normal: ArrayLike,
    /,
) -> Array:
    """Sample one exactly filtered additive stochastic convolution increment."""
    if not isinstance(noise_basis, SpatialNoiseBasis):
        raise TypeError("noise_basis must be a SpatialNoiseBasis.")
    eigenvalues = jnp.asarray(linear_eigenvalues, dtype=jnp.float64).reshape((-1,))
    normal = jnp.asarray(standard_normal, dtype=jnp.float64).reshape((-1,))
    expected = (noise_basis.rank,)
    if eigenvalues.shape != expected or normal.shape != expected:
        raise ValueError(
            f"linear_eigenvalues and standard_normal must contain one value per noise mode; expected {expected}."
        )
    factor = _stochastic_convolution_time_factor(eigenvalues, jnp.asarray(step))
    variances = noise_basis.eigenvalues * factor
    tolerance = 100.0 * jnp.finfo(variances.dtype).eps
    variances = jnp.where(
        (variances < 0.0) & (variances > -tolerance),
        0.0,
        variances,
    )
    variances = jax.lax.cond(
        jnp.any(variances < 0.0),
        lambda value: jnp.full_like(value, jnp.nan),
        lambda value: value,
        variances,
    )
    coefficients = jnp.sqrt(variances) * normal
    return jnp.tensordot(noise_basis.modes, coefficients, axes=((-1,), (0,)))


def _step_schedule(
    start: float,
    end: float,
    save_times: ArrayLike,
    max_step: float,
    /,
) -> tuple[Array, Array, Array]:
    saved = np.asarray(save_times, dtype=np.float64)
    if saved.ndim != 1 or saved.size <= 0:
        raise ValueError("save_times must be a non-empty one-dimensional array.")
    if np.any(~np.isfinite(saved)) or np.any(np.diff(saved) <= 0.0):
        raise ValueError("save_times must be finite and strictly increasing.")
    tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, abs(start), abs(end))
    if float(saved[0]) < start - tolerance or float(saved[-1]) > end + tolerance:
        raise ValueError("save_times must lie within the differential problem interval.")
    current = float(start)
    steps: list[float] = []
    save_indices: list[int] = []
    for target in saved:
        target_value = float(target)
        interval = target_value - current
        if interval < -tolerance:
            raise ValueError("save_times cannot precede the current integration time.")
        if abs(interval) <= tolerance:
            save_indices.append(len(steps))
            current = target_value
            continue
        count = max(1, int(ceil(interval / max_step)))
        local_step = interval / float(count)
        steps.extend((local_step,) * count)
        current = target_value
        save_indices.append(len(steps))
    tail = float(end) - current
    if tail > tolerance:
        count = max(1, int(ceil(tail / max_step)))
        steps.extend((tail / float(count),) * count)
    return (
        jnp.asarray(steps, dtype=jnp.float64),
        jnp.asarray(save_indices, dtype=jnp.int32),
        jnp.asarray(saved, dtype=jnp.float64),
    )


def _realization_unsupported_reason(
    spde: SemidiscreteSPDE,
    realization: WienerRealization | None,
    /,
    *,
    require_increments: bool,
) -> str | None:
    problem = spde.problem
    if not problem.stochastic:
        if realization is not None:
            return "deterministic problems do not accept a Wiener realization"
        return None
    if problem.interpretation != "ito":
        return "the specialized solver currently supports only Itô equations"
    if realization is None:
        return "stochastic problems require a Wiener realization"
    if realization.noise_shape != problem.noise_shape:
        return "the Wiener realization noise shape does not match the problem"
    if realization.noise_id != problem.noise_id:
        return "the Wiener realization noise identity does not match the problem"
    if realization.support[0] > float(problem.t0) or realization.support[1] < float(
        problem.t1
    ):
        return "the Wiener realization support does not cover the problem interval"
    if require_increments and realization.levy_area != "brownian":
        return "the specialized scheme requires Brownian increments"
    return None


def _exact_additive_modes(
    spde: SemidiscreteSPDE,
    realization: WienerRealization | None,
    drift: SemilinearDrift,
    /,
) -> _ExactAdditiveModes | str:
    reason = _realization_unsupported_reason(
        spde,
        realization,
        require_increments=True,
    )
    if reason is not None:
        return reason
    problem = spde.problem
    if not problem.stochastic:
        return "exact stochastic convolution requires a stochastic problem"
    if not problem.additive_noise:
        return "exact stochastic convolution requires additive noise"
    basis = spde.noise_basis
    if basis is None:
        return "additive stochastic convolution requires a SpatialNoiseBasis"
    coefficient = problem.wiener_terms[0].coefficient
    if not isinstance(coefficient, _ValidatedVectorField) or not isinstance(
        coefficient.field, _ConstantBasisDiffusion
    ):
        return (
            "exact stochastic convolution requires the canonical basis-only "
            "additive diffusion"
        )
    eigenvalues = drift.compatible_noise_eigenvalues
    if (
        eigenvalues is None
        or drift.compatible_noise_basis_id != basis.basis_id
        or eigenvalues.shape != (basis.rank,)
    ):
        return "the linear operator and additive noise basis do not share declared modes"
    return basis, eigenvalues


def _resolved_specialization(
    spde: SemidiscreteSPDE,
    realization: WienerRealization | None,
    scheme: SemilinearSPDEScheme,
    /,
) -> _SemilinearSpecialization | str:
    drift = spde.semilinear_drift
    if drift is None:
        return "the semidiscrete problem has no explicit semilinear decomposition"
    if scheme == "auto":
        if spde.problem.stochastic:
            modes = _exact_additive_modes(spde, realization, drift)
            if not isinstance(modes, str):
                return drift, "exact_additive", modes
        reason = _realization_unsupported_reason(
            spde,
            realization,
            require_increments=spde.problem.stochastic,
        )
        if reason is not None:
            return reason
        return drift, "exponential_euler", None
    reason = _realization_unsupported_reason(
        spde,
        realization,
        require_increments=spde.problem.stochastic,
    )
    if reason is not None:
        return reason
    if any(term.representation != "dense" for term in spde.problem.wiener_terms):
        return "semilinear specialization requires dense Wiener coefficients"
    if scheme == "exponential_euler":
        return drift, scheme, None
    if not spde.problem.stochastic:
        return "exponential Milstein requires a stochastic problem"
    if any(
        term.structure not in ("additive", "commutative")
        for term in spde.problem.wiener_terms
    ):
        return "exponential Milstein requires declared commutative noise"
    return drift, scheme, None


def _diffusion_columns(
    problem: DifferentialProblem,
    time: Array,
    state: Array,
    /,
) -> Array:
    state_shape = tuple(state.shape)
    columns = []
    for term in problem.wiener_terms:
        value = term.coefficient_array(time, state, problem.args)
        expected = state_shape + term.noise_shape
        if tuple(value.shape) != expected:
            raise ValueError(
                f"WienerTerm {term.name!r} coefficient must return shape {expected}; got {value.shape}."
            )
        columns.append(value.reshape(state_shape + (term.noise_size,)))
    return jnp.concatenate(columns, axis=-1)


def _milstein_increment(
    problem: DifferentialProblem,
    time: Array,
    state: Array,
    step: Array,
    wiener_increment: Array,
    diffusion: Array,
    /,
) -> Array:
    """Compute the commutative Milstein correction with factor JVPs."""
    directions = jnp.moveaxis(diffusion, -1, 0)

    def differentiate(direction: Array) -> Array:
        return jax.jvp(
            lambda value: _diffusion_columns(problem, time, value),
            (state,),
            (direction,),
        )[1]

    derivatives = jax.vmap(differentiate)(directions)
    noise_size = wiener_increment.size
    flattened = derivatives.reshape((noise_size, state.size, noise_size))
    iterated = wiener_increment[:, None] * wiener_increment[None, :] - step * jnp.eye(
        noise_size, dtype=wiener_increment.dtype
    )
    return (0.5 * ein.contract("ksj,kj->s", flattened, iterated)).reshape(state.shape)


def _solve_native_fallback(
    spde: SemidiscreteSPDE,
    save_times: ArrayLike,
    realization: WienerRealization | None,
    /,
    *,
    dt: float,
    solver: AbstractTemporalSolver | None,
    stepsize_controller: AbstractDifferentialStepController | None,
    adjoint: AbstractTemporalAdjoint | None,
    rtol: float,
    atol: float,
    max_steps: int | None,
    throw: bool,
) -> DifferentialSolution:
    from ._differential_solve import solve_differential, solve_differential_ensemble

    if realization is not None and realization.sample_shape:
        return solve_differential_ensemble(
            spde.problem,
            save_times=save_times,
            realization=realization,
            solver=solver,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            dt0=dt,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            throw=throw,
        )
    return solve_differential(
        spde.problem,
        save_times=save_times,
        realization=realization,
        solver=solver,
        stepsize_controller=stepsize_controller,
        adjoint=adjoint,
        dt0=dt,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        throw=throw,
    )


def _integrate_semilinear_paths(
    one_path: Callable[[Array, Array], tuple[Array, Array, Array, Array]],
    realization: WienerRealization | None,
    path_increments: Array,
    saved: Array,
    state_shape: tuple[int, ...],
    /,
) -> tuple[Array, Array, Array, Array, Array, tuple[int, ...]]:
    if realization is None:
        states, valid, terminal, terminal_valid = one_path(jr.key(0), path_increments)
        return states, valid, terminal, terminal_valid, saved, ()
    sample_shape = realization.sample_shape
    if not sample_shape:
        states, valid, terminal, terminal_valid = one_path(
            realization.path_keys, path_increments
        )
        return states, valid, terminal, terminal_valid, saved, ()
    states, valid, terminal, terminal_valid = jax.vmap(one_path)(
        realization.path_keys.reshape((-1,)),
        path_increments.reshape((realization.num_paths,) + path_increments.shape[-2:]),
    )
    return (
        states.reshape(sample_shape + (saved.size,) + state_shape),
        valid.reshape(sample_shape + (saved.size,)),
        terminal.reshape(sample_shape + state_shape),
        terminal_valid.reshape(sample_shape),
        jnp.broadcast_to(saved, sample_shape + saved.shape),
        sample_shape,
    )


def solve_semilinear_spde(
    spde: SemidiscreteSPDE,
    /,
    *,
    save_times: ArrayLike,
    realization: WienerRealization | None = None,
    dt: float,
    scheme: SemilinearSPDEScheme = "auto",
    matrix_function_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None = None,
    fallback: SemilinearFallback = "native",
    solver: AbstractTemporalSolver | None = None,
    stepsize_controller: AbstractDifferentialStepController | None = None,
    adjoint: AbstractTemporalAdjoint | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int | None = 4096,
    throw: bool = False,
) -> DifferentialSolution:
    """Integrate a semilinear SPDE with a matrix-free exponential scheme.

    ``"auto"`` preserves exact modal stochastic convolution for compatible
    additive noise and otherwise selects exponential Euler. Exponential Milstein
    uses factor JVPs and requires explicitly declared commutative Itô noise.
    Unsupported problems lower to the native temporal solver by default.
    """
    if not isinstance(spde, SemidiscreteSPDE):
        raise TypeError("solve_semilinear_spde requires a SemidiscreteSPDE.")
    if (
        spde.problem.state_geometry is not None
        and not spde.problem.state_geometry.trivial
    ):
        raise ValueError(
            "Semilinear exponential solvers do not support nontrivial state_geometry."
        )
    step_limit = float(dt)
    if not isfinite(step_limit) or step_limit <= 0.0:
        raise ValueError("dt must be finite and positive.")
    scheme = parse(scheme, SemilinearSPDEScheme, "scheme")
    fallback = parse(fallback, SemilinearFallback, "fallback")
    policy = (
        MatrixFunctionPolicy()
        if matrix_function_policy is None
        else matrix_function_policy
    )
    if not isinstance(policy, (MatrixFunctionPolicy, TaylorExponentialPolicy)):
        raise TypeError(
            "matrix_function_policy must be a MatrixFunctionPolicy or "
            "TaylorExponentialPolicy."
        )
    specialization = _resolved_specialization(spde, realization, scheme)
    if isinstance(specialization, str):
        if fallback == "error":
            raise ValueError(
                f"Specialized semilinear integration is unavailable: {specialization}."
            )
        return _solve_native_fallback(
            spde,
            save_times,
            realization,
            dt=step_limit,
            solver=solver,
            stepsize_controller=stepsize_controller,
            adjoint=adjoint,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            throw=throw,
        )
    return _solve_specialized_semilinear(
        spde, save_times, realization, step_limit, policy, specialization
    )


def _solve_specialized_semilinear(
    spde: SemidiscreteSPDE,
    save_times: ArrayLike,
    realization: WienerRealization | None,
    step_limit: float,
    policy: MatrixFunctionPolicy | TaylorExponentialPolicy,
    specialization: _SemilinearSpecialization,
    /,
) -> DifferentialSolution:
    drift, resolved_scheme, modes = specialization
    steps, save_indices, saved = _step_schedule(
        float(spde.problem.t0),
        float(spde.problem.t1),
        save_times,
        step_limit,
    )
    num_steps = steps.size
    initial_state = spde.problem.initial_state
    if isinstance(drift.linear_operator, AbstractLinearOperator) and isinstance(
        drift.linear_operator.source, ArraySpace
    ):
        initial_state = initial_state.astype(drift.linear_operator.source.dtype)
    # Admission has bound an identified, support-covering realization exactly
    # for stochastic problems; downstream execution uses that bound value.
    if realization is not None:
        ends = jnp.asarray(spde.problem.t0) + jnp.cumsum(steps)
        starts = jnp.concatenate((jnp.asarray(spde.problem.t0)[None], ends[:-1]))
        support_start, support_end = realization.support
        starts = jnp.clip(starts, support_start, support_end)
        ends = jnp.clip(ends, support_start, support_end)
        path_increments = realization.increments(
            starts,
            ends,
            dtype=initial_state.real.dtype,
        )
    else:
        path_increments = jnp.zeros((num_steps, 0))
    matrix_operator = drift.linear_operator
    if (
        not isinstance(matrix_operator, AbstractLinearOperator)
        and drift.spectral_representation is not None
    ):
        matrix_operator = drift.spectral_representation.operator

    def one_path(
        path_key: Array, wiener_increments: Array
    ) -> tuple[Array, Array, Array, Array]:
        def advance(
            carry: _SemilinearScanCarry, item: _SemilinearScanItem
        ) -> tuple[_SemilinearScanCarry, tuple[Array, Array]]:
            time, state, path_valid = carry
            step_value, step_index, wiener_increment = item
            nonlinear = drift.nonlinear(time, state, spde.problem.args)
            if modes is not None:
                noise_basis, noise_eigenvalues = modes
                normal = wiener_increment / jnp.sqrt(step_value)
                action_input = state
                noise_update = exact_modal_stochastic_convolution(
                    noise_basis,
                    noise_eigenvalues,
                    step_value,
                    normal,
                )
            elif realization is not None:
                diffusion = _diffusion_columns(spde.problem, time, state)
                local_noise = jnp.tensordot(
                    diffusion,
                    wiener_increment,
                    axes=((-1,), (0,)),
                )
                if resolved_scheme == "exponential_milstein":
                    local_noise = local_noise + _milstein_increment(
                        spde.problem,
                        time,
                        state,
                        step_value,
                        wiener_increment,
                        diffusion,
                    )
                action_input = state + local_noise
                noise_update = jnp.zeros_like(state)
            else:
                action_input = state
                noise_update = jnp.zeros_like(state)
            combined_result = matrix_exponential_phi_combination_action(
                matrix_operator,
                (action_input, nonlinear),
                step_value,
                policy=policy,
                key=(
                    jr.fold_in(path_key, step_index)
                    if isinstance(policy, TaylorExponentialPolicy)
                    else None
                ),
            )
            next_state = combined_result.value + noise_update
            next_valid = path_valid & combined_result.successful
            return (
                time + step_value,
                next_state,
                next_valid,
            ), (next_state, next_valid)

        _, (stepped, step_valid) = jax.lax.scan(
            advance,
            (
                jnp.asarray(spde.problem.t0),
                initial_state,
                jnp.asarray(True),
            ),
            (
                steps,
                jnp.arange(num_steps, dtype=jnp.uint32),
                wiener_increments,
            ),
        )
        complete = jnp.concatenate((initial_state[None, ...], stepped), axis=0)
        complete_valid = jnp.concatenate((jnp.asarray([True]), step_valid))
        return (
            complete[save_indices],
            complete_valid[save_indices],
            complete[-1],
            complete_valid[-1],
        )

    states, matrix_valid, terminal_state, terminal_valid, times, sample_shape = (
        _integrate_semilinear_paths(
            one_path, realization, path_increments, saved, spde.state_shape
        )
    )
    state_axes = tuple(range(len(sample_shape) + 1, states.ndim))
    valid = (
        matrix_valid
        & jnp.isfinite(times)
        & jnp.all(jnp.isfinite(states), axis=state_axes)
    )
    stats_steps = (
        jnp.full(sample_shape, num_steps, dtype=jnp.int32)
        if sample_shape
        else jnp.asarray(num_steps, dtype=jnp.int32)
    )
    solver_name = (
        "SemilinearExponentialMilstein"
        if resolved_scheme == "exponential_milstein"
        else "SemilinearExponentialEuler"
    )
    return DifferentialSolution(
        times=times,
        states=states,
        valid=valid,
        terminal_time=jnp.broadcast_to(jnp.asarray(spde.problem.t1), sample_shape),
        terminal_state=terminal_state,
        sample_shape=sample_shape,
        backend_result="successful",
        stats={
            "num_steps": stats_steps,
            "matrix_function_converged": jnp.all(matrix_valid, axis=-1) & terminal_valid,
            "matrix_function_method": (
                "taylor" if isinstance(policy, TaylorExponentialPolicy) else policy.method
            ),
            "matrix_function_orthogonalization": (
                "not-applicable"
                if isinstance(policy, TaylorExponentialPolicy)
                else policy.orthogonalization
            ),
            "scheme": resolved_scheme,
            "exact_stochastic_convolution": modes is not None,
            "uses_realization_increments": realization is not None,
        },
        event_mask=None,
        realization=realization,
        wiener_term_slices=spde.problem.wiener_term_slices,
        solver_name=solver_name,
        interpretation=spde.problem.interpretation,
        state_geometry_id=spde.problem.state_geometry_id,
        solver_id=f"solver:semilinear:{resolved_scheme}",
        resolved_method=(
            f"{resolved_scheme}:taylor"
            if isinstance(policy, TaylorExponentialPolicy)
            else f"{resolved_scheme}:{policy.method}"
        ),
        discretization_bundle=_semilinear_solution_bundle(
            spde,
            realization,
            num_steps,
            resolved_scheme,
        ),
    )


__all__ = [
    "SemilinearFallback",
    "SemilinearSPDEScheme",
    "exact_modal_stochastic_convolution",
    "solve_semilinear_spde",
]
