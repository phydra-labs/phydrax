#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np

import phydrax as phx
from benchmarks._io import write_json_atomic
from benchmarks._runtime import capture_environment
from benchmarks.advanced_solvers.nonlinear_peer_runners import (
    load_peer_specs,
    make_runner_request,
    python_runtime_identity,
    run_external_peer,
    run_python_peer,
    stable_fingerprint,
)
from phydrax import config as pxconfig


Family = Literal[
    "root",
    "least-squares",
    "constrained",
    "global",
    "differentiation",
    "adversarial",
]


@dataclass(frozen=True, slots=True)
class CampaignObservation:
    family: str
    case_id: str
    implementation: str
    available: bool
    availability_reason: str
    availability_detail: str | None
    expected_identity: str | None
    observed_identity: str | None
    source_revision: str | None
    initial_fingerprint: str
    result_fingerprint: str | None
    backend_success: bool | None
    backend_scope: str
    backend_status: str | None
    certified: bool | None
    certificate_kind: str
    certificate_scope: str
    certificate_value: float | None
    certificate_tolerance: float | None
    certificate_components: dict[str, float | None]
    work: float | None
    work_comparable: bool
    work_incomparability_reason: str | None
    work_unit: str | None
    work_counts: dict[str, float]
    cold_seconds: float | None
    warmup_seconds: tuple[float, ...]
    steady_seconds: tuple[float, ...]
    objective: float | None = None
    feasibility: float | None = None
    derivative_error: float | None = None

    @property
    def steady_median(self) -> float | None:
        return None if not self.steady_seconds else statistics.median(self.steady_seconds)


@dataclass(frozen=True, slots=True)
class PerformanceProfilePoint:
    family: str
    metric: Literal["primary-work", "steady-solve"]
    work_unit: str | None
    tau: float
    implementation: str
    fraction: float
    eligible_cases: int
    certified_cases: int


_PEER_MANIFEST_PATH = Path(__file__).with_name("nonlinear_peer_manifest.json")
_PEER_SPECS = load_peer_specs(_PEER_MANIFEST_PATH)
_IMPLEMENTATION_PEER = {
    "nonlinearsolve-jl": "nonlinearsolve-jl",
    "optimistix-newton": "optimistix",
    "scipy-root": "scipy",
    "scipy-least-squares": "scipy",
    "scipy-trust-constr": "scipy",
    "scipy-differential-evolution": "scipy",
    "ceres": "ceres",
    "ipopt": "ipopt",
    "nlopt": "nlopt",
    "theseus": "theseus",
    "gtsam": "gtsam",
}


def _peer_spec(implementation: str) -> Any:
    peer_id = _IMPLEMENTATION_PEER.get(implementation)
    return None if peer_id is None else _PEER_SPECS[peer_id]


@dataclass(frozen=True, slots=True)
class _RawObservation:
    family: Family
    case_id: str
    implementation: str
    available: bool
    certified: bool | None
    status: str
    work: float | None
    steady_seconds: float | None
    certificate: float | None
    objective: float | None = None
    feasibility: float | None = None
    derivative_error: float | None = None
    backend_claimed_success: bool | None = None
    availability_reason: str | None = None
    availability_detail: str | None = None
    expected_identity: str | None = None
    observed_identity: str | None = None
    source_revision: str | None = None
    work_counts: dict[str, float] | None = None
    certificate_components: dict[str, float | None] | None = None
    solution: Any = None


def _unavailable(
    family: Family,
    case_id: str,
    implementation: str,
    *,
    reason: str = "runtime-missing",
    detail: str | None = None,
) -> Any:
    spec = _peer_spec(implementation)
    observed_identity = (
        python_runtime_identity(spec)
        if spec is not None and spec.runner_kind == "python-distribution"
        else None
    )
    return _RawObservation(
        family,
        case_id,
        implementation,
        False,
        None,
        "runtime-unavailable",
        None,
        None,
        None,
        availability_reason=reason,
        availability_detail=(
            detail
            if detail is not None
            else f"No canonical runner is available for {implementation!r}."
        ),
        expected_identity=None if spec is None else spec.expected_identity,
        observed_identity=observed_identity,
        source_revision=None if spec is None else spec.source_revision,
    )


_QUASILINEAR_ROOT_SIZE = 512
_QUASILINEAR_ROOT_STEP = 0.05
_QUASILINEAR_ROOT_SPACING = 1.0 / _QUASILINEAR_ROOT_SIZE
_ROOT_IMPLEMENTATIONS = (
    "phydrax-newton",
    "phydrax-scaled-newton",
    "phydrax-robust",
    "phydrax-broyden",
    "phydrax-dfsane",
    "phydrax-lagged",
    "optimistix-newton",
    "scipy-root",
    "nonlinearsolve-jl",
)


@dataclass(frozen=True, slots=True)
class _RootCase:
    case_id: str
    relation_id: str
    corpus_id: str
    jax_residual: Callable[[Any, Any], Any]
    numpy_residual: Callable[[np.ndarray, Any], np.ndarray]
    initial: tuple[float, ...]
    args: tuple[float, ...] | None
    termination: phx.nonlinear.NonlinearTermination
    relation_parameters: tuple[tuple[str, float], ...] = ()
    domain_parameters: tuple[tuple[str, float | bool], ...] = ()
    jax_validity: Callable[[Any, Any], Any] | None = None
    numpy_validity: Callable[[np.ndarray, Any], bool] | None = None
    validity_id: str | None = None
    known_root: tuple[float, ...] | None = None
    state_scale: tuple[float, ...] | None = None
    residual_scale: tuple[float, ...] | None = None
    eligibility: tuple[
        tuple[str, bool, str | None, str | None],
        ...,
    ] = ()

    @property
    def serializable_descriptor(self) -> dict[str, Any]:
        termination = self.termination
        return {
            "case_id": self.case_id,
            "relation_id": self.relation_id,
            "corpus_id": self.corpus_id,
            "dtype": "float64",
            "initial": _json_solution(np.asarray(self.initial, dtype=np.float64)),
            "parameters": _json_solution(
                None if self.args is None else np.asarray(self.args, dtype=np.float64)
            ),
            "relation_parameters": {
                key: value for key, value in self.relation_parameters
            },
            "known_root": _json_solution(
                None
                if self.known_root is None
                else np.asarray(self.known_root, dtype=np.float64)
            ),
            "scales": {
                "state": _json_solution(
                    None
                    if self.state_scale is None
                    else np.asarray(self.state_scale, dtype=np.float64)
                ),
                "residual": _json_solution(
                    None
                    if self.residual_scale is None
                    else np.asarray(self.residual_scale, dtype=np.float64)
                ),
            },
            "domain": {
                "validity_id": self.validity_id,
                "parameters": {key: value for key, value in self.domain_parameters},
            },
            "termination": {
                "absolute_residual": termination.absolute_residual,
                "relative_residual": termination.relative_residual,
                "maximum_residual": termination.maximum_residual,
                "absolute_step": termination.absolute_step,
                "relative_step": termination.relative_step,
                "maximum_steps": termination.maximum_steps,
                "maximum_evaluations": termination.maximum_evaluations,
                "maximum_linear_iterations": termination.maximum_linear_iterations,
                "divergence_factor": termination.divergence_factor,
            },
            "eligibility": [
                {
                    "implementation": implementation,
                    "eligible": eligible,
                    "reason": reason,
                    "detail": detail,
                }
                for implementation, eligible, reason, detail in self.eligibility
            ],
        }

    @property
    def content_fingerprint(self) -> str:
        return stable_fingerprint(self.serializable_descriptor)

    def skip(self, implementation: str, /) -> tuple[str, str] | None:
        for current, eligible, reason, detail in self.eligibility:
            if current == implementation:
                if eligible:
                    return None
                return (
                    reason or "unsupported-case",
                    detail or f"{implementation!r} is not eligible for {self.case_id!r}.",
                )
        return (
            "unsupported-case",
            f"{implementation!r} is not declared for root qualification.",
        )


def _root_termination() -> Any:
    return phx.nonlinear.NonlinearTermination(
        absolute_residual=1e-8,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=200,
        maximum_evaluations=4000,
        maximum_linear_iterations=20000,
    )


def _root_eligibility(
    *,
    lagged: bool = False,
    scaled_only: bool = False,
) -> tuple[tuple[str, bool, str | None, str | None], ...]:
    rows = []
    for implementation in _ROOT_IMPLEMENTATIONS:
        eligible = (
            implementation == "phydrax-scaled-newton"
            if scaled_only
            else lagged or implementation != "phydrax-lagged"
        )
        if eligible:
            rows.append((implementation, True, None, None))
        elif scaled_only:
            rows.append(
                (
                    implementation,
                    False,
                    "unsupported-mathematics",
                    (
                        "This qualification case requires its declared root scaling "
                        "and is eligible only for phydrax-scaled-newton."
                    ),
                )
            )
        else:
            rows.append(
                (
                    implementation,
                    False,
                    "unsupported-mathematics",
                    "The case has no declared lagged linear model.",
                )
            )
    return tuple(rows)


def _periodic_gradient(value: Any) -> Any:
    return (jnp.roll(value, -1) - jnp.roll(value, 1)) / (2.0 * _QUASILINEAR_ROOT_SPACING)


def _periodic_divergence(value: Any) -> Any:
    return (jnp.roll(value, -1) - jnp.roll(value, 1)) / (2.0 * _QUASILINEAR_ROOT_SPACING)


def _quasilinear_diffusivity(value: Any) -> Any:
    return 0.02 + 0.8 * value * value


def _quasilinear_diffusion(value: Any, coefficient: Any) -> Any:
    return _periodic_divergence(coefficient * _periodic_gradient(value))


def _quasilinear_residual(value: Any, previous: Any) -> Any:
    return (
        value
        - previous
        - _QUASILINEAR_ROOT_STEP
        * _quasilinear_diffusion(value, _quasilinear_diffusivity(value))
    )


def _numpy_periodic_gradient(value: Any) -> Any:
    return (np.roll(value, -1) - np.roll(value, 1)) / (2.0 * _QUASILINEAR_ROOT_SPACING)


def _numpy_periodic_divergence(value: Any) -> Any:
    return (np.roll(value, -1) - np.roll(value, 1)) / (2.0 * _QUASILINEAR_ROOT_SPACING)


def _numpy_quasilinear_residual(value: Any, previous: Any) -> Any:
    coefficient = 0.02 + 0.8 * value * value
    diffusion = _numpy_periodic_divergence(coefficient * _numpy_periodic_gradient(value))
    return value - previous - _QUASILINEAR_ROOT_STEP * diffusion


def _jax_diagonal_polynomial(value: Any, parameters: Any) -> Any:
    return value * value - parameters


def _numpy_diagonal_polynomial(value: Any, parameters: Any) -> Any:
    return value * value - parameters


def _jax_brown_almost_linear(value: Any, parameters: Any) -> Any:
    del parameters
    return jnp.concatenate(
        [
            value[:-1] + jnp.sum(value) - (value.size + 1.0),
            jnp.asarray([jnp.prod(value) - 1.0]),
        ]
    )


def _numpy_brown_almost_linear(value: Any, parameters: Any) -> Any:
    del parameters
    return np.concatenate(
        [
            value[:-1] + np.sum(value) - (value.size + 1.0),
            np.asarray([np.prod(value) - 1.0]),
        ]
    )


def _jax_domain_restricted(value: Any, parameters: Any) -> Any:
    return jnp.where(value > 0.0, jnp.log(value) - parameters, jnp.nan)


def _numpy_domain_restricted(value: Any, parameters: Any) -> Any:
    safe = np.maximum(value, np.finfo(np.float64).tiny)
    return np.where(value > 0.0, np.log(safe) - parameters, np.nan)


def _all_positive_jax(value: Any, parameters: Any) -> Any:
    del parameters
    return jnp.all(value > 0.0)


def _all_positive_numpy(value: Any, parameters: Any) -> Any:
    del parameters
    return bool(np.all(value > 0.0))


def _jax_singular_start_rational(value: Any, parameters: Any) -> Any:
    del parameters
    return jnp.asarray(
        [
            value[0],
            10.0 * value[0] / (value[0] + 0.1) + 2.0 * value[1] ** 2,
        ]
    )


def _numpy_singular_start_rational(value: Any, parameters: Any) -> Any:
    del parameters
    with np.errstate(divide="ignore", invalid="ignore"):
        second = 10.0 * value[0] / (value[0] + 0.1) + 2.0 * value[1] ** 2
    return np.asarray([value[0], second])


def _singular_domain_jax(value: Any, parameters: Any) -> Any:
    del parameters
    return value[0] > -0.1


def _singular_domain_numpy(value: Any, parameters: Any) -> Any:
    del parameters
    return bool(value[0] > -0.1)


def _jax_tiny_column(value: Any, parameters: Any) -> Any:
    del parameters
    return jnp.asarray([value[0] - 2.0, 1e-200 * (value[1] - 3.0)])


def _numpy_tiny_column(value: Any, parameters: Any) -> Any:
    del parameters
    return np.asarray([value[0] - 2.0, 1e-200 * (value[1] - 3.0)])


def _lagged_root_method(case_id: Any, initial: Any) -> Any:
    space = phx.linalg.ArraySpace(initial.shape, dtype=initial.dtype)
    if case_id == "diagonal-polynomial":
        policy = phx.linalg.LinearSolvePolicy(
            phx.linalg.GMRES(restart=8),
            tolerance=phx.linalg.TolerancePolicy(
                relative=1e-10,
                absolute=1e-12,
                max_steps=64,
            ),
        )

        def operator(state: Any, args: Any) -> Any:
            del args
            return phx.linalg.FunctionLinearOperator(
                lambda direction: state * direction,
                source=space,
                target=space,
                operator_id="benchmark-lagged-diagonal-polynomial",
            )

        damping = 0.5
    elif case_id == "quasilinear-diffusion":
        policy = phx.linalg.LinearSolvePolicy(
            phx.linalg.MINRES(),
            tolerance=phx.linalg.TolerancePolicy(
                relative=1e-10,
                absolute=1e-12,
                max_steps=512,
            ),
        )

        def operator(state: Any, args: Any) -> Any:
            del args
            coefficient = _quasilinear_diffusivity(state)
            return phx.linalg.FunctionLinearOperator(
                lambda direction: (
                    direction
                    - _QUASILINEAR_ROOT_STEP
                    * _quasilinear_diffusion(direction, coefficient)
                ),
                source=space,
                target=space,
                properties=phx.linalg.OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={
                        "self_adjoint": "construction",
                        "positive_definite": "construction",
                    },
                ),
                operator_id="benchmark-lagged-quasilinear-diffusion",
            )

        damping = 1.0
    else:
        return None
    return phx.nonlinear.NonlinearRichardson(
        phx.nonlinear.LaggedLinearSolveUpdate(
            operator,
            linear_policy=policy,
            damping=damping,
            update_id=f"benchmark-lagged-{case_id}",
        )
    )


def _make_root_cases() -> Any:
    grid = np.arange(_QUASILINEAR_ROOT_SIZE, dtype=np.float64)
    previous = (
        0.45
        + 0.35 * np.sin(2.0 * np.pi * grid / _QUASILINEAR_ROOT_SIZE)
        + 0.12 * np.sin(6.0 * np.pi * grid / _QUASILINEAR_ROOT_SIZE)
    )
    return {
        "diagonal-polynomial": _RootCase(
            "diagonal-polynomial",
            "diagonal-square-minus-parameter",
            "more-garbow-hillstrom",
            _jax_diagonal_polynomial,
            _numpy_diagonal_polynomial,
            (1.0,) * 8,
            tuple(float(value) for value in np.arange(1.0, 9.0)),
            _root_termination(),
            relation_parameters=(("power", 2.0),),
            eligibility=_root_eligibility(lagged=True),
        ),
        "brown-almost-linear": _RootCase(
            "brown-almost-linear",
            "brown-almost-linear-coupled-product",
            "more-garbow-hillstrom",
            _jax_brown_almost_linear,
            _numpy_brown_almost_linear,
            (0.5,) * 8,
            None,
            _root_termination(),
            relation_parameters=(("dimension", 8.0), ("product_target", 1.0)),
            eligibility=_root_eligibility(),
        ),
        "domain-restricted": _RootCase(
            "domain-restricted",
            "positive-logarithm-minus-parameter",
            "domain-restricted",
            _jax_domain_restricted,
            _numpy_domain_restricted,
            (0.5,) * 8,
            tuple(float(value) for value in np.linspace(-1.0, 1.0, 8)),
            _root_termination(),
            relation_parameters=(("logarithm_base", math.e),),
            domain_parameters=(("lower_bound", 0.0), ("strict", True)),
            jax_validity=_all_positive_jax,
            numpy_validity=_all_positive_numpy,
            validity_id="all-state-components-positive",
            eligibility=_root_eligibility(),
        ),
        "quasilinear-diffusion": _RootCase(
            "quasilinear-diffusion",
            "periodic-quasilinear-implicit-diffusion",
            "structured-operator",
            _quasilinear_residual,
            _numpy_quasilinear_residual,
            tuple(float(value) for value in previous),
            tuple(float(value) for value in previous),
            _root_termination(),
            relation_parameters=(
                ("step", _QUASILINEAR_ROOT_STEP),
                ("spacing", _QUASILINEAR_ROOT_SPACING),
                ("diffusivity_floor", 0.02),
                ("diffusivity_quadratic", 0.8),
            ),
            eligibility=_root_eligibility(lagged=True),
        ),
        "singular-start-rational": _RootCase(
            "singular-start-rational",
            "singular-start-rational-quadratic",
            "singular-jacobians",
            _jax_singular_start_rational,
            _numpy_singular_start_rational,
            (3.0, 0.0),
            None,
            _root_termination(),
            relation_parameters=(
                ("rational_numerator_scale", 10.0),
                ("denominator_shift", 0.1),
                ("quadratic_scale", 2.0),
            ),
            domain_parameters=(
                ("coordinate", 0.0),
                ("lower_bound", -0.1),
                ("strict", True),
            ),
            jax_validity=_singular_domain_jax,
            numpy_validity=_singular_domain_numpy,
            validity_id="first-state-greater-than-minus-0.1",
            known_root=(0.0, 0.0),
            eligibility=_root_eligibility(),
        ),
        "tiny-column-underflow": _RootCase(
            "tiny-column-underflow",
            "tiny-column-linear",
            "scalar-pathologies",
            _jax_tiny_column,
            _numpy_tiny_column,
            (0.0, 0.0),
            None,
            _root_termination(),
            relation_parameters=(
                ("first_target", 2.0),
                ("second_target", 3.0),
                ("second_equation_scale", 1e-200),
            ),
            known_root=(2.0, 3.0),
            state_scale=(2.0, 3.0),
            residual_scale=(1.0, 1e-200),
            eligibility=_root_eligibility(scaled_only=True),
        ),
    }


_ROOT_CASES = _make_root_cases()


def _root_cases() -> Any:
    return _ROOT_CASES


def _independent_root_certificate(
    case: _RootCase,
    solution: Any,
    /,
    *,
    residual_scale: Any = None,
) -> tuple[bool, float, dict[str, float | None]]:
    state = np.asarray(solution, dtype=np.float64)
    expected_shape = (len(case.initial),)
    shape_valid = state.shape == expected_shape
    if not shape_valid:
        return (
            False,
            math.inf,
            {
                "physical_residual_norm": math.inf,
                "physical_residual_threshold": case.termination.absolute_residual,
                "solver_scaled_residual_norm": math.inf,
                "state_finite": 0.0,
                "residual_finite": 0.0,
                "valid": 0.0,
                "shape_valid": 0.0,
                "known_root_error": None,
            },
        )
    parameters = None if case.args is None else np.asarray(case.args, dtype=np.float64)
    residual = np.asarray(case.numpy_residual(state, parameters), dtype=np.float64)
    initial = np.asarray(case.initial, dtype=np.float64)
    initial_residual = np.asarray(
        case.numpy_residual(initial, parameters),
        dtype=np.float64,
    )
    state_finite = bool(np.all(np.isfinite(state)))
    residual_finite = bool(np.all(np.isfinite(residual)))
    valid = (
        True
        if case.numpy_validity is None
        else bool(case.numpy_validity(state, parameters))
    )
    physical_norm = float(np.linalg.norm(residual))
    initial_norm = float(np.linalg.norm(initial_residual))
    threshold = (
        case.termination.absolute_residual
        + case.termination.relative_residual * initial_norm
    )
    if case.termination.maximum_residual is not None:
        threshold = min(threshold, case.termination.maximum_residual)
    declared_scale = residual_scale if residual_scale is not None else case.residual_scale
    scale = (
        np.ones_like(residual)
        if declared_scale is None
        else np.asarray(declared_scale, dtype=np.float64)
    )
    scale_valid = bool(
        scale.shape == residual.shape
        and np.all(np.isfinite(scale))
        and np.all(scale > 0.0)
    )
    scaled_norm = (
        float(np.linalg.norm(residual / scale))
        if scale_valid and residual_finite
        else math.inf
    )
    known_root_error = (
        None
        if case.known_root is None
        else float(
            np.linalg.norm(
                state - np.asarray(case.known_root, dtype=np.float64),
                ord=np.inf,
            )
        )
    )
    known_root_tolerance = (
        None if case.known_root is None else case.termination.absolute_residual
    )
    known_root_valid = (
        True
        if known_root_error is None
        else bool(
            math.isfinite(known_root_error)
            and known_root_tolerance is not None
            and known_root_error <= known_root_tolerance
        )
    )
    certified = bool(
        state_finite
        and residual_finite
        and valid
        and math.isfinite(physical_norm)
        and physical_norm <= threshold
        and known_root_valid
    )
    return (
        certified,
        physical_norm,
        {
            "physical_residual_norm": physical_norm,
            "physical_residual_threshold": threshold,
            "solver_scaled_residual_norm": scaled_norm,
            "state_finite": float(state_finite),
            "residual_finite": float(residual_finite),
            "valid": float(valid),
            "shape_valid": 1.0,
            "known_root_error": known_root_error,
            "known_root_tolerance": known_root_tolerance,
        },
    )


def _root_raw_observation(
    case_id: str,
    implementation: str,
    status: str,
    work: float | None,
    elapsed: float,
    backend_claimed_success: bool | None,
    solution: Any,
    work_counts: dict[str, float],
    /,
    *,
    residual_scale: Any = None,
) -> _RawObservation:
    certified, certificate, components = _independent_root_certificate(
        _root_cases()[case_id],
        solution,
        residual_scale=residual_scale,
    )
    return _RawObservation(
        "root",
        case_id,
        implementation,
        True,
        certified,
        status,
        work,
        elapsed,
        certificate,
        backend_claimed_success=backend_claimed_success,
        work_counts=work_counts,
        certificate_components=components,
        solution=solution,
    )


def _run_root(case_id: Any, implementation: Any) -> Any:
    case = _root_cases()[case_id]
    skipped = case.skip(implementation)
    if skipped is not None:
        reason, detail = skipped
        return _unavailable(
            "root",
            case_id,
            implementation,
            reason=reason,
            detail=detail,
        )
    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    initial = jnp.asarray(case.initial, dtype=jnp.float64)
    args = None if case.args is None else jnp.asarray(case.args, dtype=jnp.float64)
    space = phx.linalg.ArraySpace(initial.shape, dtype=initial.dtype)
    validity = (
        None
        if case.jax_validity is None
        else lambda state, residual, auxiliary, current_args: case.jax_validity(
            state,
            current_args,
        )
    )
    problem = phx.nonlinear.NonlinearSystemProblem(
        case.jax_residual,
        state_space=space,
        residual_space=space,
        validity=validity,
        trial_validity=case.jax_validity,
        trial_validity_id=case.validity_id,
        problem_id=case.relation_id,
    )
    termination = case.termination
    if implementation == "nonlinearsolve-jl":
        return _unavailable("root", case_id, implementation)
    if implementation == "scipy-root":
        scipy_optimize = __import__(
            "scipy.optimize",
            fromlist=["root"],
        )
        start = time.perf_counter()
        result = scipy_optimize.root(
            lambda value: case.numpy_residual(
                np.asarray(value, dtype=np.float64),
                (None if case.args is None else np.asarray(case.args, dtype=np.float64)),
            ),
            np.asarray(case.initial, dtype=np.float64),
            method="hybr",
            options={"maxfev": termination.maximum_evaluations},
        )
        elapsed = time.perf_counter() - start
        state = np.asarray(result.x, dtype=np.float64)
        return _root_raw_observation(
            case_id,
            implementation,
            str(result.status),
            float(result.nfev),
            elapsed,
            bool(result.success),
            state,
            {"residual_evaluations": float(result.nfev)},
        )
    if implementation == "optimistix-newton":
        if (
            importlib.util.find_spec("optimistix") is None
            or importlib.util.find_spec("lineax") is None
        ):
            return _unavailable(
                "root",
                case_id,
                implementation,
                reason="dependency-missing",
                detail=(
                    "Optional peer 'optimistix' (and its 'lineax' dependency) "
                    "is not installed."
                ),
            )
        try:
            optx = importlib.import_module("optimistix")
        except ImportError as error:
            return _unavailable(
                "root",
                case_id,
                implementation,
                reason="dependency-missing",
                detail=f"Optional peer 'optimistix' could not be imported: {error}",
            )
        solver = optx.Newton(rtol=0.0, atol=termination.absolute_residual)
        start = time.perf_counter()
        result = optx.root_find(
            case.jax_residual,
            solver,
            initial,
            args=args,
            max_steps=termination.maximum_steps,
            throw=False,
        )
        jax.block_until_ready(result.value)
        elapsed = time.perf_counter() - start
        return _root_raw_observation(
            case_id,
            implementation,
            str(result.result),
            float(result.stats["num_steps"]),
            elapsed,
            bool(result.result == optx.RESULTS.successful),
            result.value,
            {"iterations": float(result.stats["num_steps"])},
        )
    if implementation == "phydrax-scaled-newton":
        policy = None
        if case.state_scale is not None and case.residual_scale is not None:
            scaling = phx.nonlinear.NonlinearScaling(
                jnp.asarray(case.state_scale, dtype=initial.dtype),
                jnp.asarray(case.residual_scale, dtype=initial.dtype),
                scaling_id=f"benchmark/{case.relation_id}",
            )
            policy = phx.nonlinear.NonlinearScalingPolicy(
                "explicit",
                explicit=scaling,
            )
        start = time.perf_counter()
        transformed = phx.nonlinear.scale_root(
            problem,
            initial,
            policy=policy,
            args=args,
        )
        result = phx.nonlinear.root(
            transformed,
            initial,
            method=phx.nonlinear.NewtonKrylov(),
            termination=termination,
            args=args,
        )
        jax.block_until_ready(result.state)
        elapsed = time.perf_counter() - start
        residual_evaluations = float(result.diagnostics.residual_evaluations) + 1.0
        return _root_raw_observation(
            case_id,
            implementation,
            str(int(result.status)),
            residual_evaluations,
            elapsed,
            bool(result.successful),
            result.state,
            {
                "residual_evaluations": residual_evaluations,
                "scale_preparation_residual_evaluations": 1.0,
                "jvp_evaluations": float(result.diagnostics.jvp_evaluations),
                "vjp_evaluations": float(result.diagnostics.vjp_evaluations),
                "linear_iterations": float(result.diagnostics.linear_iterations),
            },
            residual_scale=transformed.scaling.residual_scale,
        )
    methods = {
        "phydrax-newton": phx.nonlinear.NewtonKrylov(),
        "phydrax-robust": phx.nonlinear.RobustRoot(),
        "phydrax-broyden": phx.nonlinear.Broyden("good"),
        "phydrax-dfsane": phx.nonlinear.DFSANE(),
    }
    if implementation == "phydrax-lagged":
        lagged_method = _lagged_root_method(case_id, initial)
        if lagged_method is not None:
            methods["phydrax-lagged"] = lagged_method
    if implementation not in methods:
        return None
    start = time.perf_counter()
    result = methods[implementation].solve(
        problem,
        initial,
        termination=termination,
        args=args,
    )
    jax.block_until_ready(result.state)
    elapsed = time.perf_counter() - start
    work = float(result.diagnostics.residual_evaluations)
    return _root_raw_observation(
        case_id,
        implementation,
        str(int(result.status)),
        work,
        elapsed,
        bool(result.successful),
        result.state,
        {
            "residual_evaluations": work,
            "jvp_evaluations": float(result.diagnostics.jvp_evaluations),
            "vjp_evaluations": float(result.diagnostics.vjp_evaluations),
            "linear_iterations": float(result.diagnostics.linear_iterations),
        },
    )


def _least_squares_cases() -> Any:
    time_axis = jnp.linspace(0.0, 1.0, 32)
    observations = 3.0 * jnp.exp(-2.0 * time_axis)
    return {
        "exponential-fit": (
            lambda x, a: x[0] * jnp.exp(-x[1] * time_axis) - observations,
            jnp.asarray([1.0, 1.0]),
            None,
            None,
        ),
        "rank-deficient": (
            lambda x, a: jnp.asarray([x[0] + x[1] - 1.0, 2.0 * x[0] + 2.0 * x[1] - 2.0]),
            jnp.zeros(2),
            None,
            None,
        ),
        "active-bounds": (
            lambda x, a: x - a,
            jnp.asarray([0.2, 0.2]),
            jnp.asarray([2.0, -0.5]),
            phx.optim.Bounds(0.0, 1.0),
        ),
        "robust-outlier": (
            lambda x, a: x[0] - a,
            jnp.asarray([0.0]),
            jnp.concatenate([jnp.ones(31), jnp.asarray([100.0])]),
            None,
        ),
    }


def _independent_least_squares_certificate(
    case_id: str,
    parameters: Any,
    /,
) -> dict[str, Any]:
    value = np.asarray(parameters, dtype=np.float64)
    if case_id == "exponential-fit":
        axis = np.linspace(0.0, 1.0, 32, dtype=np.float64)
        observations = 3.0 * np.exp(-2.0 * axis)
        residual = value[0] * np.exp(-value[1] * axis) - observations
        jacobian = np.stack(
            (
                np.exp(-value[1] * axis),
                -value[0] * axis * np.exp(-value[1] * axis),
            ),
            axis=1,
        )
        lower = np.full_like(value, -np.inf)
        upper = np.full_like(value, np.inf)
        objective = 0.5 * float(residual @ residual)
        gradient = jacobian.T @ residual
    elif case_id == "rank-deficient":
        residual = np.asarray(
            [value[0] + value[1] - 1.0, 2.0 * value[0] + 2.0 * value[1] - 2.0]
        )
        jacobian = np.asarray([[1.0, 1.0], [2.0, 2.0]])
        lower = np.full_like(value, -np.inf)
        upper = np.full_like(value, np.inf)
        objective = 0.5 * float(residual @ residual)
        gradient = jacobian.T @ residual
    elif case_id == "active-bounds":
        residual = value - np.asarray([2.0, -0.5])
        lower = np.zeros_like(value)
        upper = np.ones_like(value)
        objective = 0.5 * float(residual @ residual)
        gradient = residual
    elif case_id == "robust-outlier":
        observations = np.concatenate(
            (np.ones(31, dtype=np.float64), np.asarray([100.0]))
        )
        residual = value[0] - observations
        absolute = np.abs(residual)
        objective = float(
            np.sum(np.where(absolute <= 1.0, 0.5 * residual**2, absolute - 0.5))
        )
        gradient = np.asarray([np.sum(np.clip(residual, -1.0, 1.0))])
        lower = np.full_like(value, -np.inf)
        upper = np.full_like(value, np.inf)
    else:
        raise ValueError(f"unknown least-squares case {case_id!r}")
    stationarity = value - np.clip(value - gradient, lower, upper)
    feasibility = float(
        max(
            np.max(np.maximum(lower - value, 0.0), initial=0.0),
            np.max(np.maximum(value - upper, 0.0), initial=0.0),
        )
    )
    certificate = float(np.linalg.norm(stationarity, ord=np.inf))
    finite = bool(
        np.all(np.isfinite(residual))
        and np.isfinite(objective)
        and np.isfinite(certificate)
    )
    return {
        "certificate": certificate,
        "objective": objective,
        "feasibility": feasibility,
        "certified": finite and certificate <= 1e-6 and feasibility <= 1e-6,
        "components": {
            "stationarity": certificate,
            "feasibility": feasibility,
        },
    }


def _run_least_squares(case_id: Any, implementation: Any) -> Any:
    if case_id == "robust-outlier" and implementation == "phydrax-pounders":
        return _unavailable(
            "least-squares",
            case_id,
            implementation,
            reason="unsupported-case",
            detail="POUNDERS does not implement robust-loss residual models.",
        )
    residual, initial, args, bounds = _least_squares_cases()[case_id]
    if case_id == "robust-outlier":
        graph = phx.optim.ResidualGraphProblem.from_residual(residual, problem_id=case_id)
        block = phx.optim.ResidualBlock(
            lambda values, current_args: residual(values[0], current_args),
            ("parameters",),
            loss=phx.optim.HuberLoss(1.0),
            block_id="robust",
        )
        graph = phx.optim.ResidualGraphProblem(
            graph.parameter_blocks, (block,), problem_id=case_id
        )
        problem = graph.as_least_squares_problem()
    else:
        problem = phx.optim.NonlinearLeastSquaresProblem(
            residual,
            bounds=bounds,
            problem_id=case_id,
        )
    if implementation in ("nonlinearsolve-jl", "ceres", "theseus"):
        return _unavailable("least-squares", case_id, implementation)
    if implementation == "scipy-least-squares":
        if case_id == "robust-outlier":
            return _unavailable(
                "least-squares",
                case_id,
                implementation,
                reason="unsupported-case",
                detail="The canonical SciPy runner excludes graph robust losses.",
            )
        scipy_optimize = __import__(
            "scipy.optimize",
            fromlist=["least_squares"],
        )
        lower = -jnp.inf * jnp.ones_like(initial)
        upper = jnp.inf * jnp.ones_like(initial)
        if bounds is not None:
            lower, upper = bounds.materialize(initial)
        start = time.perf_counter()
        scipy_result = scipy_optimize.least_squares(
            lambda value: np.asarray(
                residual(jnp.asarray(value), args),
                dtype=np.float64,
            ),
            np.asarray(initial),
            bounds=(np.asarray(lower), np.asarray(upper)),
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=5000,
        )
        elapsed = time.perf_counter() - start
        parameters = np.asarray(scipy_result.x, dtype=np.float64)
        evidence = _independent_least_squares_certificate(case_id, parameters)
        return _RawObservation(
            "least-squares",
            case_id,
            implementation,
            True,
            evidence["certified"],
            str(scipy_result.status),
            float(scipy_result.nfev),
            elapsed,
            evidence["certificate"],
            objective=evidence["objective"],
            feasibility=evidence["feasibility"],
            backend_claimed_success=bool(scipy_result.success),
            solution=parameters,
            work_counts={
                "residual_evaluations": float(scipy_result.nfev),
                "jacobian_evaluations": float(scipy_result.njev),
            },
            certificate_components=evidence["components"],
        )
    methods = {
        "phydrax-lm": (
            phx.optim.BoundedLevenbergMarquardt()
            if bounds is not None
            else phx.optim.LevenbergMarquardt()
        ),
        "phydrax-dogleg": phx.optim.DoglegLeastSquares(
            "dogbox" if bounds is not None else "traditional"
        ),
        "phydrax-pounders": phx.optim.POUNDERS(initial_radius=0.25),
    }
    method = methods.get(implementation)
    if method is None:
        return None
    termination = phx.optim.OptimizationTermination(
        absolute_optimality=1e-6,
        relative_optimality=0.0,
        maximum_steps=200,
        maximum_evaluations=5000,
    )
    start = time.perf_counter()
    result = phx.optim.least_squares(
        problem,
        initial,
        method=method,
        termination=termination,
        args=args,
    )
    jax.block_until_ready(result.parameters)
    elapsed = time.perf_counter() - start
    evidence = _independent_least_squares_certificate(case_id, result.parameters)
    return _RawObservation(
        "least-squares",
        case_id,
        implementation,
        True,
        evidence["certified"],
        str(int(result.status)),
        float(result.diagnostics.residual_evaluations),
        elapsed,
        evidence["certificate"],
        objective=evidence["objective"],
        feasibility=evidence["feasibility"],
        backend_claimed_success=bool(result.successful),
        solution=result.parameters,
        work_counts={
            "residual_evaluations": float(result.diagnostics.residual_evaluations),
            "jvp_evaluations": float(result.diagnostics.jvp_evaluations),
            "vjp_evaluations": float(result.diagnostics.vjp_evaluations),
            "linear_iterations": float(result.diagnostics.linear_iterations),
        },
        certificate_components=evidence["components"],
    )


def _constrained_cases() -> Any:
    equality = phx.optim.NonlinearConstraint(
        lambda x, a: jnp.asarray([jnp.sum(x)]),
        lower=1.0,
        upper=1.0,
        constraint_id="sum",
    )
    circle = phx.optim.NonlinearConstraint(
        lambda x, a: jnp.asarray([jnp.sum(x * x)]),
        lower=1.0,
        upper=1.0,
        constraint_id="circle",
    )
    return {
        "equality-quadratic": phx.optim.MinimizationProblem(
            lambda x, a: jnp.sum((x - jnp.asarray([0.2, 0.8])) ** 2),
            constraints=(equality,),
            problem_id="equality-quadratic",
        ),
        "circle": phx.optim.MinimizationProblem(
            lambda x, a: jnp.sum((x - jnp.asarray([0.0, 1.0])) ** 2),
            constraints=(circle,),
            problem_id="circle",
        ),
        "bound-equality": phx.optim.MinimizationProblem(
            lambda x, a: jnp.sum((x - jnp.asarray([0.2, 0.8])) ** 2),
            bounds=phx.optim.Bounds(0.0, jnp.inf),
            constraints=(equality,),
            problem_id="bound-equality",
        ),
    }


def _independent_constrained_certificate(
    case_id: str,
    parameters: Any,
    /,
) -> dict[str, Any]:
    value = np.asarray(parameters, dtype=np.float64)
    target = np.asarray([0.0, 1.0]) if case_id == "circle" else np.asarray([0.2, 0.8])
    objective = float(np.sum((value - target) ** 2))
    gradient = 2.0 * (value - target)
    if case_id == "circle":
        equality_residual = np.asarray([float(value @ value - 1.0)])
        equality_jacobian = (2.0 * value)[None, :]
    else:
        equality_residual = np.asarray([float(np.sum(value) - 1.0)])
        equality_jacobian = np.ones((1, value.size), dtype=np.float64)
    active_lower = (
        np.flatnonzero(value <= 1e-6)
        if case_id == "bound-equality"
        else np.empty(0, dtype=np.int64)
    )
    columns = [equality_jacobian.T]
    if active_lower.size:
        columns.append(-np.eye(value.size, dtype=np.float64)[:, active_lower])
    multiplier_matrix = np.concatenate(columns, axis=1)
    multipliers = np.linalg.lstsq(multiplier_matrix, -gradient, rcond=None)[0]
    lower_multipliers = multipliers[1:]
    stationarity = gradient + multiplier_matrix @ multipliers
    primal_feasibility = float(np.max(np.abs(equality_residual), initial=0.0))
    if case_id == "bound-equality":
        primal_feasibility = max(
            primal_feasibility,
            float(np.max(np.maximum(-value, 0.0), initial=0.0)),
        )
    dual_feasibility = float(np.max(np.maximum(-lower_multipliers, 0.0), initial=0.0))
    complementarity = float(
        np.max(
            np.abs(lower_multipliers * value[active_lower]),
            initial=0.0,
        )
    )
    stationarity_norm = float(np.linalg.norm(stationarity, ord=np.inf))
    certificate = max(
        primal_feasibility,
        stationarity_norm,
        dual_feasibility,
        complementarity,
    )
    finite = all(
        np.isfinite(item)
        for item in (
            objective,
            certificate,
            primal_feasibility,
            stationarity_norm,
            dual_feasibility,
            complementarity,
        )
    )
    return {
        "certificate": certificate,
        "objective": objective,
        "feasibility": primal_feasibility,
        "certified": finite and certificate <= 1e-6,
        "components": {
            "primal_feasibility": primal_feasibility,
            "stationarity": stationarity_norm,
            "dual_feasibility": dual_feasibility,
            "complementarity": complementarity,
        },
    }


def _run_constrained(case_id: Any, implementation: Any) -> Any:
    problem = _constrained_cases()[case_id]
    methods = {
        "phydrax-sqp": phx.optim.SQP(
            filter_globalization=phx.optim.FilterGlobalization(),
            hessian_update="exact",
        ),
        "phydrax-ipm": phx.optim.PrimalDualInteriorPoint(
            mode="dense-filter",
        ),
        "scipy-trust-constr": phx.optim.SciPyMinimize(
            "trust-constr",
            options={"gtol": 1e-9},
        ),
        "ipopt": None,
    }
    method = methods.get(implementation)
    if method is None:
        return (
            _unavailable("constrained", case_id, implementation)
            if implementation == "ipopt"
            else None
        )
    termination = phx.optim.OptimizationTermination(
        absolute_optimality=1e-6,
        relative_optimality=0.0,
        maximum_steps=200,
    )
    start = time.perf_counter()
    result = phx.optim.minimize(
        problem,
        jnp.asarray([0.5, 0.5]),
        method=method,
        termination=termination,
    )
    jax.block_until_ready(result.parameters)
    elapsed = time.perf_counter() - start
    evidence = _independent_constrained_certificate(case_id, result.parameters)
    return _RawObservation(
        "constrained",
        case_id,
        implementation,
        True,
        evidence["certified"],
        str(int(result.status)),
        float(result.diagnostics.objective_evaluations),
        elapsed,
        evidence["certificate"],
        objective=evidence["objective"],
        feasibility=evidence["feasibility"],
        backend_claimed_success=bool(result.successful),
        solution=result.parameters,
        work_counts={
            "objective_evaluations": float(result.diagnostics.objective_evaluations),
            "gradient_evaluations": float(result.diagnostics.gradient_evaluations),
            "constraint_evaluations": float(result.diagnostics.constraint_evaluations),
            "linear_solves": float(result.diagnostics.linear_solves),
            "linear_iterations": float(result.diagnostics.linear_iterations),
        },
        certificate_components=evidence["components"],
    )


def _global_cases() -> Any:
    return {
        "rastrigin": lambda x: (
            10.0 * x.size + jnp.sum(x * x - 10.0 * jnp.cos(2.0 * jnp.pi * x))
        ),
        "double-well": lambda x: jnp.sum((x * x - 1.0) ** 2),
        "rosenbrock": lambda x: jnp.sum(
            100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2
        ),
    }


def _run_global(case_id: Any, implementation: Any) -> Any:
    objective = _global_cases()[case_id]
    problem = phx.optim.MinimizationProblem(
        lambda x, a: objective(x),
        bounds=phx.optim.Bounds(-5.0, 5.0),
        problem_id=case_id,
    )
    termination = phx.optim.OptimizationTermination(
        absolute_optimality=1e-5,
        relative_optimality=0.0,
        maximum_steps=1000,
        maximum_evaluations=20000,
    )
    if implementation == "nlopt":
        return _unavailable("global", case_id, implementation)
    if implementation == "scipy-differential-evolution":
        scipy_optimize = __import__(
            "scipy.optimize",
            fromlist=["differential_evolution"],
        )
        start = time.perf_counter()
        scipy_result = scipy_optimize.differential_evolution(
            lambda value: float(objective(jnp.asarray(value))),
            [(-5.0, 5.0)] * 4,
            seed=11,
            maxiter=250,
            popsize=8,
            polish=True,
        )
        elapsed = time.perf_counter() - start
        parameters = jnp.asarray(scipy_result.x)
        gradient = jax.grad(objective)(parameters)
        objective_value = float(scipy_result.fun)
        feasibility = 0.0
        certificate = abs(objective_value)
        return _RawObservation(
            "global",
            case_id,
            implementation,
            True,
            bool(
                jnp.isfinite(scipy_result.fun)
                and certificate <= termination.absolute_optimality
            ),
            "0" if scipy_result.success else "1",
            float(scipy_result.nfev),
            elapsed,
            certificate,
            objective=objective_value,
            feasibility=feasibility,
            backend_claimed_success=bool(scipy_result.success),
            solution=parameters,
            work_counts={
                "objective_evaluations": float(scipy_result.nfev),
            },
            certificate_components={
                "objective_gap": certificate,
                "projected_stationarity": float(jnp.linalg.norm(gradient, ord=jnp.inf)),
                "feasibility": feasibility,
            },
        )
    start = time.perf_counter()
    if implementation == "phydrax-multistart":
        result = phx.optim.multistart_minimize(
            problem,
            jnp.full((4,), 0.25),
            policy=phx.optim.MultiStartPolicy(count=16, seed=11),
            termination=termination,
        ).best
    elif implementation == "phydrax-bobyqa":
        result = phx.optim.minimize(
            problem,
            jnp.full((4,), 0.25),
            method=phx.optim.BOBYQA(initial_radius=1.0),
            termination=termination,
        )
    else:
        return None
    jax.block_until_ready(result.parameters)
    elapsed = time.perf_counter() - start
    gradient = jax.grad(objective)(result.parameters)
    bounds = problem.bounds
    if bounds is None:
        raise RuntimeError("Global benchmark problem requires explicit bounds.")
    projected = bounds.projected_gradient(
        result.parameters,
        gradient,
    )
    stationarity = float(jnp.linalg.norm(projected, ord=jnp.inf))
    feasibility = float(bounds.violation(result.parameters))
    objective_value = float(result.objective)
    certificate = abs(objective_value)
    independently_certified = (
        jnp.isfinite(result.objective)
        & (certificate <= termination.absolute_optimality)
        & (feasibility <= termination.absolute_optimality)
    )
    return _RawObservation(
        "global",
        case_id,
        implementation,
        True,
        bool(independently_certified),
        str(int(result.status)),
        float(result.diagnostics.objective_evaluations),
        elapsed,
        certificate,
        objective=objective_value,
        feasibility=feasibility,
        backend_claimed_success=bool(result.successful),
        solution=result.parameters,
        work_counts={
            "objective_evaluations": float(result.diagnostics.objective_evaluations),
        },
        certificate_components={
            "objective_gap": certificate,
            "projected_stationarity": stationarity,
            "feasibility": feasibility,
        },
    )


def _run_differentiation(case_id: Any, implementation: Any) -> Any:
    if implementation != "phydrax-implicit":
        return None
    problem = phx.nonlinear.NonlinearSystemProblem(lambda x, a: x * x - a)
    state = jnp.asarray([2.0])
    start = time.perf_counter()
    if case_id == "root-first-order":
        result = phx.nonlinear.root_solution_jvp(
            problem, state, jnp.asarray([4.0]), jnp.asarray([1.0])
        )
        expected = jnp.asarray([0.25])
    elif case_id == "root-second-order":
        result = phx.nonlinear.root_solution_second_jvp(
            problem, state, jnp.asarray([4.0]), jnp.asarray([1.0])
        )
        expected = jnp.asarray([-0.03125])
    else:
        return None
    jax.block_until_ready(result.value)
    elapsed = time.perf_counter() - start
    error = float(jnp.linalg.norm(result.value - expected))
    return _RawObservation(
        "differentiation",
        case_id,
        implementation,
        True,
        bool(jnp.isfinite(error) and error <= 1e-8),
        str(int(result.evidence.status)),
        1.0,
        elapsed,
        error,
        derivative_error=error,
        backend_claimed_success=bool(result.evidence.successful),
        solution=result.value,
        work_counts={"derivative_evaluations": 1.0},
        certificate_components={
            "derivative_error": error,
            "implicit_residual": float(result.evidence.residual_norm),
        },
    )


def _run_adversarial(case_id: Any, implementation: Any) -> Any:
    if implementation != "phydrax-robust":
        return None
    start = time.perf_counter()
    if case_id == "permutation":
        problem = phx.nonlinear.NonlinearSystemProblem(lambda x, a: x * x - a)
        permutation = jnp.asarray([2, 0, 1])
        initial = jnp.ones(3)
        args = jnp.asarray([1.0, 4.0, 9.0])
        first = phx.nonlinear.RobustRoot().solve(
            problem,
            initial,
            args=args,
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1e-8,
                relative_residual=0.0,
                maximum_steps=100,
                maximum_evaluations=1000,
                maximum_linear_iterations=5000,
            ),
        )
        second = phx.nonlinear.RobustRoot().solve(
            problem,
            initial[permutation],
            args=args[permutation],
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1e-8,
                relative_residual=0.0,
                maximum_steps=100,
                maximum_evaluations=1000,
                maximum_linear_iterations=5000,
            ),
        )
        inverse = jnp.argsort(permutation)
        error = float(jnp.linalg.norm(first.state - second.state[inverse]))
        backend_success = bool(first.successful & second.successful)
        certified = bool(jnp.isfinite(error) and error <= 1e-8)
        work_counts = {
            "residual_evaluations": float(
                first.diagnostics.residual_evaluations
                + second.diagnostics.residual_evaluations
            ),
        }
    elif case_id == "domain":
        vi = phx.nonlinear.VariationalInequalityProblem(
            lambda x, a: jnp.where(x >= 0.0, x - 1.0, jnp.nan),
            phx.nonlinear.Bounds(0.0, jnp.inf),
        )
        result = phx.nonlinear.SemismoothNewton(feasibility="preserve-box").solve(
            vi, jnp.asarray([-1.0])
        )
        error = float(result.certificate.natural_residual_norm)
        backend_success = bool(result.successful)
        certified = bool(jnp.isfinite(error) and error <= 1e-8)
        work_counts = {"iterations": float(result.diagnostics.iterations)}
    else:
        return None
    elapsed = time.perf_counter() - start
    return _RawObservation(
        "adversarial",
        case_id,
        implementation,
        True,
        certified,
        "0" if backend_success else "1",
        next(iter(work_counts.values())),
        elapsed,
        error,
        backend_claimed_success=backend_success,
        solution=(
            {"error": error}
            if case_id == "domain"
            else {"first": first.state, "second": second.state}
        ),
        work_counts=work_counts,
        certificate_components={"behavioral_error": error},
    )


def _json_solution(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_solution(value.item())
    if isinstance(value, dict):
        return {str(key): _json_solution(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_json_solution(item) for item in value]
    array = np.asarray(value)
    return {
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "values": _json_solution(array.tolist()),
    }


def _case_initial_evidence(family: Family, case_id: str) -> Any:
    if family == "root":
        case = _root_cases()[case_id]
        initial = np.asarray(case.initial, dtype=np.float64)
        args = None if case.args is None else np.asarray(case.args, dtype=np.float64)
        return initial, args, case.content_fingerprint
    elif family == "least-squares":
        _, initial, args, _ = _least_squares_cases()[case_id]
    elif family == "constrained":
        initial = jnp.asarray([0.5, 0.5])
        args = None
    elif family == "global":
        initial = jnp.full((4,), 0.25)
        args = {
            "bounds": [-5.0, 5.0],
            "dimension": 4,
            "seed": 11,
        }
    elif family == "differentiation":
        initial = jnp.asarray([2.0])
        args = {
            "parameters": [4.0],
            "direction": [1.0],
            "order": 1 if case_id == "root-first-order" else 2,
        }
    else:
        initial = jnp.ones(3) if case_id == "permutation" else jnp.asarray([-1.0])
        args = (
            jnp.asarray([1.0, 4.0, 9.0])
            if case_id == "permutation"
            else {"bounds": [0.0, None]}
        )
    fingerprint = stable_fingerprint(
        {
            "family": family,
            "case_id": case_id,
            "initial": _json_solution(initial),
            "args": _json_solution(args),
        }
    )
    return initial, args, fingerprint


def _runner_payload(family: Family, case_id: str) -> Any:
    initial, args, fingerprint = _case_initial_evidence(family, case_id)
    if family == "root":
        case = _root_cases()[case_id]
        return {
            "family": family,
            **case.serializable_descriptor,
            "case_fingerprint": fingerprint,
            "initial_fingerprint": fingerprint,
        }
    return {
        "family": family,
        "case_id": case_id,
        "initial": _json_solution(initial),
        "args": _json_solution(args),
        "initial_fingerprint": fingerprint,
    }


def _primary_work_key(family: Family) -> tuple[str, str]:
    return {
        "root": ("residual_evaluations", "residual-evaluations"),
        "least-squares": ("residual_evaluations", "residual-evaluations"),
        "constrained": ("objective_evaluations", "objective-evaluations"),
        "global": ("objective_evaluations", "objective-evaluations"),
        "differentiation": (
            "derivative_evaluations",
            "derivative-evaluations",
        ),
        "adversarial": ("behavior_evaluations", "behavior-evaluations"),
    }[family]


def _external_raw_observation(
    family: Family,
    case_id: str,
    implementation: str,
    response: Any,
    elapsed: float,
) -> Any:
    if not response["available"]:
        return _unavailable(
            family,
            case_id,
            implementation,
            reason=response["availability_reason"],
            detail="External runner reported itself unavailable.",
        )
    if not isinstance(response["solution"], list):
        return _unavailable(
            family,
            case_id,
            implementation,
            reason="runner-error",
            detail="External runner solution must be one numeric JSON array.",
        )
    parameters = (
        np.asarray(response["solution"], dtype=np.float64)
        if family == "root"
        else jnp.asarray(response["solution"], dtype=jnp.float64)
    )
    objective_value = None
    feasibility = 0.0
    components: dict[str, float | None]
    if family == "root":
        case = _root_cases()[case_id]
        certified, certificate, components = _independent_root_certificate(
            case,
            parameters,
        )
    elif family == "least-squares":
        evidence = _independent_least_squares_certificate(case_id, parameters)
        certificate = evidence["certificate"]
        feasibility = evidence["feasibility"]
        objective_value = evidence["objective"]
        certified = evidence["certified"]
        components = evidence["components"]
    elif family == "constrained":
        evidence = _independent_constrained_certificate(case_id, parameters)
        certificate = evidence["certificate"]
        feasibility = evidence["feasibility"]
        objective_value = evidence["objective"]
        certified = evidence["certified"]
        components = evidence["components"]
    elif family == "global":
        value = np.asarray(parameters, dtype=np.float64)
        if case_id == "rastrigin":
            objective_value = float(
                10.0 * value.size
                + np.sum(value * value - 10.0 * np.cos(2.0 * np.pi * value))
            )
        elif case_id == "double-well":
            objective_value = float(np.sum((value * value - 1.0) ** 2))
        elif case_id == "rosenbrock":
            objective_value = float(
                np.sum(
                    100.0 * (value[1:] - value[:-1] ** 2) ** 2 + (1.0 - value[:-1]) ** 2
                )
            )
        else:
            raise ValueError(f"unknown global case {case_id!r}")
        certificate = abs(objective_value)
        certified = bool(np.isfinite(objective_value) and certificate <= 1e-5)
        components = {
            "objective_gap": certificate,
            "feasibility": 0.0,
        }
    else:
        return _unavailable(
            family,
            case_id,
            implementation,
            reason="unsupported-case",
            detail="No external certificate evaluator exists for this family.",
        )
    counts = {str(key): float(value) for key, value in response["work_counts"].items()}
    primary_key, _ = _primary_work_key(family)
    backend = response["backend"]
    return _RawObservation(
        family,
        case_id,
        implementation,
        True,
        certified,
        str(backend.get("status_code", "unknown")),
        counts.get(primary_key),
        elapsed,
        certificate,
        objective=objective_value,
        feasibility=feasibility,
        backend_claimed_success=backend.get("claimed_success"),
        expected_identity=response["observed_identity"],
        observed_identity=response["observed_identity"],
        source_revision=response["source_revision"],
        work_counts=counts,
        certificate_components=components,
        solution=parameters,
    )


def _execute_raw_once(
    family: Family,
    case_id: str,
    implementation: str,
    runner: Callable[[str, str], _RawObservation | None],
) -> _RawObservation:
    if family == "root":
        skipped = _root_cases()[case_id].skip(implementation)
        if skipped is not None:
            reason, detail = skipped
            return _unavailable(
                family,
                case_id,
                implementation,
                reason=reason,
                detail=detail,
            )
    spec = _peer_spec(implementation)
    payload = _runner_payload(family, case_id)
    fingerprint = payload["initial_fingerprint"]
    if spec is None:
        try:
            raw = runner(case_id, implementation)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            return _unavailable(
                family,
                case_id,
                implementation,
                reason="runner-error",
                detail=f"{type(error).__name__}: {error}",
            )
        if raw is None:
            return _unavailable(
                family,
                case_id,
                implementation,
                reason="unsupported-case",
                detail="Implementation does not support this canonical case.",
            )
        revision = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return replace(
            raw,
            expected_identity="phydrax-native",
            observed_identity="phydrax-native",
            source_revision=revision,
        )
    request = make_runner_request(
        spec,
        family,
        case_id,
        implementation,
        fingerprint,
        payload,
    )
    if spec.runner_kind == "external-process":
        start = time.perf_counter()
        invocation = run_external_peer(request, spec)
        elapsed = time.perf_counter() - start
        if invocation.response is None:
            return _unavailable(
                family,
                case_id,
                implementation,
                reason=invocation.reason or "runner-error",
                detail=invocation.detail,
            )
        try:
            return _external_raw_observation(
                family,
                case_id,
                implementation,
                invocation.response,
                elapsed,
            )
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            return _unavailable(
                family,
                case_id,
                implementation,
                reason="runner-error",
                detail=f"malformed external result: {type(error).__name__}: {error}",
            )
    holder: list[_RawObservation | None] = []

    def callback() -> Any:
        raw = runner(case_id, implementation)
        holder.append(raw)
        if raw is None:
            return {
                "backend": {
                    "attempted": False,
                    "completed": False,
                    "claimed_success": None,
                    "status_code": None,
                },
                "solution": None,
                "work_counts": {},
            }
        return {
            "backend": {
                "attempted": raw.available,
                "completed": raw.available,
                "claimed_success": raw.backend_claimed_success,
                "status_code": raw.status,
            },
            "solution": _json_solution(raw.solution),
            "work_counts": raw.work_counts or {},
        }

    invocation = run_python_peer(request, spec, callback)
    if invocation.response is None:
        return _unavailable(
            family,
            case_id,
            implementation,
            reason=invocation.reason or "runner-error",
            detail=invocation.detail,
        )
    raw = holder[0]
    if raw is None:
        return _unavailable(
            family,
            case_id,
            implementation,
            reason="unsupported-case",
            detail="Python peer does not support this canonical case.",
        )
    return replace(
        raw,
        expected_identity=spec.expected_identity,
        observed_identity=invocation.observed_identity,
        source_revision=spec.source_revision,
    )


def _finite_or_none(value: float | None) -> Any:
    if value is None:
        return None
    value_ = float(value)
    return value_ if math.isfinite(value_) else None


def _certificate_contract(family: Family) -> Any:
    return {
        "root": ("physical-root-residual", "equation", 1e-8),
        "least-squares": (
            "projected-normal-stationarity",
            "local",
            1e-6,
        ),
        "constrained": ("active-kkt-residual", "local", 1e-6),
        "global": ("known-global-target-gap", "global", 1e-5),
        "differentiation": (
            "analytic-derivative-error",
            "derivative",
            1e-8,
        ),
        "adversarial": (
            "metamorphic-behavior-error",
            "behavioral",
            1e-8,
        ),
    }[family]


def _backend_claim_scope(family: Family) -> Any:
    return {
        "root": "equation",
        "least-squares": "local",
        "constrained": "local",
        "global": "algorithm",
        "differentiation": "derivative",
        "adversarial": "behavioral",
    }[family]


def _to_observation(
    raw: _RawObservation,
    initial_fingerprint: str,
    *,
    cold_seconds: float | None,
    warmup_seconds: tuple[float, ...],
    steady_seconds: tuple[float, ...],
) -> CampaignObservation:
    spec = _peer_spec(raw.implementation)
    source_revision = (
        raw.source_revision
        if raw.source_revision is not None
        else (None if spec is None else spec.source_revision)
    )
    if not raw.available:
        return CampaignObservation(
            family=raw.family,
            case_id=raw.case_id,
            implementation=raw.implementation,
            available=False,
            availability_reason=raw.availability_reason or "runtime-missing",
            availability_detail=raw.availability_detail,
            expected_identity=raw.expected_identity,
            observed_identity=raw.observed_identity,
            source_revision=source_revision,
            initial_fingerprint=initial_fingerprint,
            result_fingerprint=None,
            backend_success=None,
            backend_scope="unavailable",
            backend_status=None,
            certified=None,
            certificate_kind="unavailable",
            certificate_scope="unavailable",
            certificate_value=None,
            certificate_tolerance=None,
            certificate_components={},
            work=None,
            work_unit=None,
            work_comparable=False,
            work_incomparability_reason="implementation was unavailable",
            work_counts={},
            cold_seconds=None,
            warmup_seconds=(),
            steady_seconds=(),
        )
    serialized_solution = _json_solution(raw.solution)
    result_id = stable_fingerprint({"result": serialized_solution})
    certificate_kind, certificate_scope, tolerance = _certificate_contract(raw.family)
    components = {
        str(key): _finite_or_none(value)
        for key, value in (raw.certificate_components or {}).items()
    }
    if not components:
        components = {"certificate_value": _finite_or_none(raw.certificate)}
        if raw.feasibility is not None:
            components["feasibility"] = _finite_or_none(raw.feasibility)
    primary_key, primary_unit = _primary_work_key(raw.family)
    counts = {
        str(key): float(value)
        for key, value in (raw.work_counts or {}).items()
        if math.isfinite(float(value))
    }
    external_process = spec is not None and spec.runner_kind == "external-process"
    work_comparable = primary_key in counts
    return CampaignObservation(
        family=raw.family,
        case_id=raw.case_id,
        implementation=raw.implementation,
        available=True,
        availability_reason="available",
        availability_detail=None,
        expected_identity=raw.expected_identity or "phydrax-native",
        observed_identity=(
            raw.observed_identity or raw.expected_identity or "phydrax-native"
        ),
        source_revision=source_revision,
        initial_fingerprint=initial_fingerprint,
        result_fingerprint=result_id,
        backend_success=raw.backend_claimed_success,
        backend_scope=_backend_claim_scope(raw.family),
        backend_status=raw.status,
        certified=bool(raw.certified),
        certificate_kind=certificate_kind,
        certificate_scope=certificate_scope,
        certificate_value=_finite_or_none(raw.certificate),
        certificate_tolerance=tolerance,
        certificate_components=components,
        work=counts.get(primary_key),
        work_unit=primary_unit if work_comparable else None,
        work_comparable=work_comparable,
        work_incomparability_reason=(
            None
            if work_comparable
            else f"runner did not report required {primary_key!r} work"
        ),
        work_counts=counts,
        cold_seconds=None if external_process else cold_seconds,
        warmup_seconds=() if external_process else warmup_seconds,
        steady_seconds=() if external_process else steady_seconds,
        objective=_finite_or_none(raw.objective),
        feasibility=_finite_or_none(raw.feasibility),
        derivative_error=_finite_or_none(raw.derivative_error),
    )


def _timed_observation(
    family: Family,
    case_id: str,
    implementation: str,
    runner: Callable[[str, str], _RawObservation | None],
    *,
    warmup: int,
    repeats: int,
) -> CampaignObservation:
    _, _, initial_fingerprint = _case_initial_evidence(family, case_id)
    cold = _execute_raw_once(family, case_id, implementation, runner)
    if not cold.available:
        return _to_observation(
            cold,
            initial_fingerprint,
            cold_seconds=None,
            warmup_seconds=(),
            steady_seconds=(),
        )
    warm_rows = [
        _execute_raw_once(family, case_id, implementation, runner) for _ in range(warmup)
    ]
    steady_rows = [
        _execute_raw_once(family, case_id, implementation, runner) for _ in range(repeats)
    ]
    failed = next(
        (row for row in (*warm_rows, *steady_rows) if not row.available),
        None,
    )
    if failed is not None:
        return _to_observation(
            failed,
            initial_fingerprint,
            cold_seconds=None,
            warmup_seconds=(),
            steady_seconds=(),
        )
    warmup_seconds = tuple(
        float(seconds) for row in warm_rows if (seconds := row.steady_seconds) is not None
    )
    steady_seconds = tuple(
        float(seconds)
        for row in steady_rows
        if (seconds := row.steady_seconds) is not None
    )
    if len(warmup_seconds) != len(warm_rows) or len(steady_seconds) != len(steady_rows):
        raise RuntimeError("Available timing sample omitted steady_seconds.")
    return _to_observation(
        steady_rows[-1],
        initial_fingerprint,
        cold_seconds=cold.steady_seconds,
        warmup_seconds=warmup_seconds,
        steady_seconds=steady_seconds,
    )


def run_campaign(
    family: Family,
    /,
    *,
    warmup: int = 1,
    repeats: int = 3,
) -> list[CampaignObservation]:
    warmup_ = int(warmup)
    repeats_ = int(repeats)
    if warmup_ < 0 or repeats_ < 1:
        raise ValueError("warmup must be non-negative and repeats must be positive.")
    if family == "root":
        pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    runners: dict[
        str,
        tuple[
            list[str],
            list[str],
            Callable[[str, str], _RawObservation | None],
        ],
    ] = {
        "root": (
            list(_root_cases()),
            list(_ROOT_IMPLEMENTATIONS),
            _run_root,
        ),
        "least-squares": (
            list(_least_squares_cases()),
            [
                "phydrax-lm",
                "phydrax-dogleg",
                "phydrax-pounders",
                "scipy-least-squares",
                "nonlinearsolve-jl",
                "ceres",
                "theseus",
            ],
            _run_least_squares,
        ),
        "constrained": (
            list(_constrained_cases()),
            [
                "phydrax-sqp",
                "phydrax-ipm",
                "scipy-trust-constr",
                "ipopt",
            ],
            _run_constrained,
        ),
        "global": (
            list(_global_cases()),
            [
                "phydrax-multistart",
                "phydrax-bobyqa",
                "scipy-differential-evolution",
                "nlopt",
            ],
            _run_global,
        ),
        "differentiation": (
            ["root-first-order", "root-second-order"],
            ["phydrax-implicit"],
            _run_differentiation,
        ),
        "adversarial": (
            ["permutation", "domain"],
            ["phydrax-robust"],
            _run_adversarial,
        ),
    }
    cases, implementations, runner = runners[family]
    return [
        _timed_observation(
            family,
            case_id,
            implementation,
            runner,
            warmup=warmup_,
            repeats=repeats_,
        )
        for case_id in cases
        for implementation in implementations
    ]


def performance_profile(
    observations: list[CampaignObservation],
    /,
    *,
    taus: tuple[float, ...] = (1.0, 1.5, 2.0, 4.0, 10.0),
    metric: Literal["primary-work", "steady-solve"] = "primary-work",
) -> list[PerformanceProfilePoint]:
    if metric not in ("primary-work", "steady-solve"):
        raise ValueError("metric must be 'primary-work' or 'steady-solve'.")
    tau_values = tuple(float(tau) for tau in taus)
    if any(not math.isfinite(tau) or tau < 1.0 for tau in tau_values):
        raise ValueError("Performance-profile taus must be finite and at least one.")
    profile: list[PerformanceProfilePoint] = []
    families = sorted({row.family for row in observations})
    for family in families:
        family_rows = [row for row in observations if row.family == family]
        units: tuple[str | None, ...]
        if metric == "primary-work":
            units = tuple(
                sorted(
                    {
                        row.work_unit
                        for row in family_rows
                        if row.available
                        and row.work is not None
                        and row.work_unit is not None
                    }
                )
            )
        else:
            units = (None,)
        for unit in units:
            comparable = [
                row
                for row in family_rows
                if row.available
                and row.backend_success is True
                and (metric == "steady-solve" or row.work_unit == unit)
            ]
            implementations = sorted({row.implementation for row in comparable})
            ratios: dict[tuple[str, str], float] = {}
            eligible_cases: list[str] = []
            for case_id in sorted({row.case_id for row in family_rows}):
                rows = [row for row in comparable if row.case_id == case_id]
                values = {
                    row.implementation: (
                        row.work if metric == "primary-work" else row.steady_median
                    )
                    for row in rows
                }
                eligible_values = [
                    float(value)
                    for row in rows
                    if row.backend_success is True
                    and row.certified is True
                    and (value := values[row.implementation]) is not None
                ]
                if len(rows) < 2 or not eligible_values:
                    continue
                eligible_cases.append(case_id)
                best = min(eligible_values)
                for row in rows:
                    value = values[row.implementation]
                    if (
                        row.backend_success is True
                        and row.certified is True
                        and value is not None
                    ):
                        ratios[(case_id, row.implementation)] = float(value) / max(
                            best, 1e-30
                        )
            if not eligible_cases:
                continue
            for implementation in implementations:
                certified_cases = sum(
                    (case_id, implementation) in ratios for case_id in eligible_cases
                )
                for tau in tau_values:
                    fraction = sum(
                        ratios.get((case_id, implementation), math.inf) <= tau
                        for case_id in eligible_cases
                    ) / len(eligible_cases)
                    profile.append(
                        PerformanceProfilePoint(
                            family,
                            metric,
                            unit,
                            tau,
                            implementation,
                            fraction,
                            len(eligible_cases),
                            certified_cases,
                        )
                    )
    return profile


def superiority_audit(
    observations: list[CampaignObservation],
    /,
) -> dict[str, Any]:
    families = sorted({row.family for row in observations})
    portfolio_coverage = {}
    for family in families:
        cases = {row.case_id for row in observations if row.family == family}
        covered = {
            row.case_id
            for row in observations
            if row.family == family
            and row.implementation.startswith("phydrax-")
            and row.certified is True
            and row.backend_success is True
            and (family != "global" or row.certificate_scope == "global")
        }
        portfolio_coverage[family] = {
            "certified_cases": len(covered),
            "total_cases": len(cases),
            "complete": covered == cases,
        }
    false_successes = [
        {
            "family": row.family,
            "case_id": row.case_id,
            "implementation": row.implementation,
            "backend_status": row.backend_status,
            "backend_scope": row.backend_scope,
            "certificate_kind": row.certificate_kind,
            "certificate_value": row.certificate_value,
        }
        for row in observations
        if row.available and row.backend_success is True and row.certified is False
    ]
    backend_false_negatives = [
        {
            "family": row.family,
            "case_id": row.case_id,
            "implementation": row.implementation,
            "backend_status": row.backend_status,
            "backend_scope": row.backend_scope,
        }
        for row in observations
        if row.available and row.backend_success is False and row.certified is True
    ]
    peer_ids = sorted(
        {
            row.implementation
            for row in observations
            if not row.implementation.startswith("phydrax-")
        }
    )
    unavailable_peers = [
        {
            "implementation": implementation,
            "cases": [
                {
                    "family": row.family,
                    "case_id": row.case_id,
                    "reason": (
                        row.availability_reason
                        if not row.available
                        else "backend-or-certificate-failed"
                    ),
                }
                for row in observations
                if row.implementation == implementation
                and (
                    not row.available
                    or row.backend_success is not True
                    or row.certified is not True
                )
            ],
        }
        for implementation in peer_ids
        if any(
            row.implementation == implementation
            and (
                not row.available
                or row.backend_success is not True
                or row.certified is not True
            )
            for row in observations
        )
    ]
    coverage_complete = all(value["complete"] for value in portfolio_coverage.values())
    return {
        "portfolio_coverage": portfolio_coverage,
        "false_successes": false_successes,
        "backend_false_negatives": backend_false_negatives,
        "unavailable_peers": unavailable_peers,
        "claim_ready": (
            coverage_complete and not false_successes and not unavailable_peers
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "family",
        choices=(
            "root",
            "least-squares",
            "constrained",
            "global",
            "differentiation",
            "adversarial",
            "all",
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    arguments = parser.parse_args(argv)
    families = (
        (
            "root",
            "least-squares",
            "constrained",
            "global",
            "differentiation",
            "adversarial",
        )
        if arguments.family == "all"
        else (arguments.family,)
    )
    observations = [
        observation
        for family in families
        for observation in run_campaign(
            family,
            warmup=arguments.warmup,
            repeats=arguments.repeats,
        )
    ]
    profiles = [
        *performance_profile(observations, metric="primary-work"),
        *performance_profile(observations, metric="steady-solve"),
    ]
    manifest = json.loads(_PEER_MANIFEST_PATH.read_text())
    audit = superiority_audit(observations)
    payload = {
        "campaign": {
            "families": list(families),
            "warmup": arguments.warmup,
            "repeats": arguments.repeats,
            "certificate_source": "independent-physical",
            "timing_policy": "cold-then-warmup-then-steady",
            "external_timing_policy": "excluded-process-boundary",
        },
        "environment": capture_environment().to_dict(),
        "source_fingerprint": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "observations": [asdict(value) for value in observations],
        "performance_profiles": [asdict(value) for value in profiles],
        "superiority_audit": audit,
        "passed": audit["claim_ready"],
        "peer_manifest": {
            "path": str(_PEER_MANIFEST_PATH),
            "fingerprint": stable_fingerprint(manifest),
        },
    }
    write_json_atomic(arguments.output, payload)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
