#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Koopman/VAMP nonlinear slow modes, Weak-SINDy discovery, and asynchronous spectra."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._model import AbstractArrayModel
from ..._strict import StrictModule
from ...dynamics._layout import StateLayout
from ...dynamics._trajectory import TrajectoryData, TrajectoryTransitions
from ...dynamics.identification._dmd import EDMDResult, fit_edmd
from ...dynamics.identification._features import (
    AbstractFeatureLibrary,
    PolynomialFeatureLibrary,
)
from ...dynamics.identification._preprocessing import delay_embed
from ...dynamics.identification._sindy import fit_sindy, SINDyResult
from ...dynamics.identification._sindy_design import (
    SINDyProblem,
    WeakSINDyFormulation,
    WindowQuadrature,
)
from ...dynamics.identification._sparse_regression import (
    AbstractSparseRegression,
    SequentialThresholdedLeastSquares,
    ThresholdSpace,
)
from ...dynamics.identification._variational_kinetics import (
    fit_tica,
    fit_vac,
    fit_vamp,
    LaggedPairWeighting,
    VACResult,
    VAMPResult,
)
from ...dynamics.identification._variational_training import (
    fit_variational_kinetic_model,
    VariationalKineticFitResult,
    VariationalKineticTrainingPolicy,
)
from ...linalg import HermitianSpectrum
from ...signal._advanced import (
    cross_spectrum_and_coherence,
    multitaper_spectrum,
    MultitaperSpectrumResult,
    resample_nonuniform,
)
from ...signal._rkhs_spectral import (
    estimate_rkhs_spectrum,
    RKHSSpectralPlan,
    RKHSSpectralResult,
)
from ...typing import checked, parse, PRNGKey
from ..core import FinanceEvidenceBinding, PhysicalLaw


type SlowModeMethod = Literal["vamp", "edmd", "tica", "vac", "variational-kinetic"]
type HayashiYoshidaInputKind = Literal["levels", "increments"]

# Asymptotic optimal bandwidth constant for the Parzen realized kernel (BN-HLS 2009).
_PARZEN_BANDWIDTH_CONSTANT = 3.5134


def _koopman_evidence(data_id: str, model_id: str, route: str) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "koopman-data-evidence", "data": data_id}),),
        (canonical_fingerprint({"kind": "koopman-model-evidence", "model": model_id}),),
        (canonical_fingerprint({"kind": "koopman-numerical-evidence", "route": route}),),
        (
            canonical_fingerprint(
                {"kind": "koopman-use-evidence", "trade_emission": False}
            ),
        ),
    )


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _nonnegative_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return value


def _positive_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _nonnegative_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _nonempty_token(value: str, name: str, /) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _as_trajectory_data(
    states: ArrayLike | TrajectoryData,
    times: ArrayLike | None,
    valid_mask: ArrayLike | None,
    data_id: str,
    /,
) -> TrajectoryData:
    if isinstance(states, TrajectoryData):
        return states
    arr = jnp.asarray(states, dtype=jnp.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim == 2:
        capacity, state_dim = arr.shape
        case_shape: tuple[int, ...] = ()
        case_axes: tuple[str, ...] = ()
    elif arr.ndim == 3:
        case_count, capacity, state_dim = arr.shape
        case_shape = (case_count,)
        case_axes = ("case",)
    else:
        raise ValueError(
            "states must have shape (T,), (T, D), or (C, T, D), or be a TrajectoryData."
        )
    if capacity < 2 or state_dim < 1:
        raise ValueError(
            "Trajectory requires at least two time steps and positive state dim."
        )
    coords = (
        jnp.arange(capacity, dtype=jnp.float64)
        if times is None
        else jnp.asarray(times, dtype=jnp.float64)
    )
    layout = StateLayout(
        (state_dim,),
        axes=("state",),
        component_names=tuple(f"x_{idx}" for idx in range(state_dim)),
    )
    return TrajectoryData(
        coords,
        arr,
        state_layout=layout,
        sample_valid=valid_mask,
        case_axes=case_axes if case_shape else None,
        source_id=data_id,
    )


def _implied_timescales_from_spectrum(
    magnitudes: Array,
    physical_lag: Array,
    uniform_lag: Array,
    valid: Array,
    /,
) -> tuple[Array, Array]:
    abs_vals = jnp.abs(magnitudes)
    admissible = (
        valid
        & uniform_lag
        & jnp.isfinite(abs_vals)
        & jnp.isfinite(physical_lag)
        & (physical_lag > 0.0)
        & (abs_vals > 0.0)
        & (abs_vals < 1.0)
    )
    safe = jnp.where(admissible, abs_vals, jnp.asarray(0.5, dtype=abs_vals.dtype))
    timescales = -physical_lag / jnp.log(safe)
    return (
        jnp.where(admissible, timescales, jnp.asarray(jnp.nan, dtype=abs_vals.dtype)),
        admissible,
    )


# ---------------------------------------------------------------------------
# 1. Nonlinear Koopman / VAMP / TICA / VAC / EDMD Slow-Mode Extraction
# ---------------------------------------------------------------------------


@final
class NonlinearSlowModePlan(StrictModule):
    """Declared market-agnostic nonlinear slow-mode extraction configuration."""

    method: SlowModeMethod = eqx.field(static=True)
    lag: int = eqx.field(static=True)
    n_modes: int = eqx.field(static=True)
    delays: tuple[int, ...] = eqx.field(static=True)
    polynomial_degree: int = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    weighting: LaggedPairWeighting = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        method: SlowModeMethod = "vamp",
        lag: int = 1,
        n_modes: int = 2,
        delays: Sequence[int] = (),
        polynomial_degree: int = 2,
        regularization: float = 1.0e-6,
        weighting: LaggedPairWeighting = LaggedPairWeighting.GEOMETRIC,
    ) -> None:
        resolved_method = parse(method, SlowModeMethod, "method")
        resolved_lag = _positive_int(lag, "lag")
        resolved_modes = _positive_int(n_modes, "n_modes")
        resolved_delays = tuple(_nonnegative_int(d, "delays") for d in delays)
        if len(set(resolved_delays)) != len(resolved_delays):
            raise ValueError("delays must contain unique nonnegative integers.")
        resolved_degree = _positive_int(polynomial_degree, "polynomial_degree")
        resolved_reg = _positive_float(regularization, "regularization")
        if not isinstance(weighting, LaggedPairWeighting):
            raise TypeError("weighting must be a LaggedPairWeighting.")
        self.method = resolved_method
        self.lag = resolved_lag
        self.n_modes = resolved_modes
        self.delays = resolved_delays
        self.polynomial_degree = resolved_degree
        self.regularization = resolved_reg
        self.weighting = weighting
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-nonlinear-slow-mode-plan",
                "method": resolved_method,
                "lag": resolved_lag,
                "n_modes": resolved_modes,
                "delays": resolved_delays,
                "polynomial_degree": resolved_degree,
                "regularization": resolved_reg,
                "weighting": weighting.value,
            }
        )


@final
class NonlinearSlowModeResult(StrictModule):
    """Extracted slow eigenfunctions, VAMP-2 score, implied timescales, and spectral gap."""

    slow_modes: Array
    eigenvalues: Array
    vamp2_score: Array
    implied_timescales: Array
    timescale_admissible: Array
    spectral_gap: Array
    valid: Array
    status: Array
    backend: VAMPResult | EDMDResult | VACResult | VariationalKineticFitResult
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    method: SlowModeMethod = eqx.field(static=True)


def _extract_vamp_result(
    trajectory: TrajectoryData,
    plan: NonlinearSlowModePlan,
    law: PhysicalLaw,
    data_id: str,
    library: AbstractFeatureLibrary | None,
    /,
) -> NonlinearSlowModeResult:
    lib = (
        PolynomialFeatureLibrary(
            trajectory.state_layout,
            degree=plan.polynomial_degree,
            include_bias=False,
        )
        if library is None
        else library
    )
    fitted = fit_vamp(
        trajectory,
        lib,
        lag=plan.lag,
        n_modes=plan.n_modes,
        regularization=plan.regularization,
        weighting=plan.weighting,
    )
    safe_states = jnp.where(
        trajectory.sample_valid[..., None],
        trajectory.states,
        jnp.zeros_like(trajectory.states),
    )
    slow_modes = fitted.transform_source(safe_states)
    singular_vals = fitted.diagnostics.singular_values
    timescales, admissible = _implied_timescales_from_spectrum(
        singular_vals,
        fitted.diagnostics.lag.physical_lag_mean,
        fitted.diagnostics.lag.uniform_physical_lag,
        fitted.valid,
    )
    return NonlinearSlowModeResult(
        slow_modes=slow_modes,
        eigenvalues=singular_vals,
        vamp2_score=fitted.diagnostics.score,
        implied_timescales=timescales,
        timescale_admissible=admissible,
        spectral_gap=fitted.diagnostics.minimum_singular_gap,
        valid=fitted.valid,
        status=fitted.status,
        backend=fitted,
        evidence=_koopman_evidence(data_id, plan.plan_id, "koopman-vamp"),
        data_id=data_id,
        plan_id=plan.plan_id,
        law_id=law.law_id,
        method="vamp",
    )


def _extract_vac_or_tica_result(
    trajectory: TrajectoryData,
    plan: NonlinearSlowModePlan,
    law: PhysicalLaw,
    data_id: str,
    library: AbstractFeatureLibrary | None,
    /,
) -> NonlinearSlowModeResult:
    if plan.method == "tica":
        fitted = fit_tica(
            trajectory,
            lag=plan.lag,
            n_modes=plan.n_modes,
            regularization=plan.regularization,
            weighting=plan.weighting,
        )
        route = "koopman-tica"
    else:
        lib = (
            PolynomialFeatureLibrary(
                trajectory.state_layout,
                degree=plan.polynomial_degree,
                include_bias=False,
            )
            if library is None
            else library
        )
        fitted = fit_vac(
            trajectory,
            lib,
            lag=plan.lag,
            n_modes=plan.n_modes,
            regularization=plan.regularization,
            weighting=plan.weighting,
        )
        route = "koopman-vac"
    safe_states = jnp.where(
        trajectory.sample_valid[..., None],
        trajectory.states,
        jnp.zeros_like(trajectory.states),
    )
    slow_modes = fitted.transform(safe_states)
    timescales, admissible = fitted.implied_timescales()
    vamp2_score = jnp.sum(jnp.square(jnp.abs(fitted.eigenvalues)))
    return NonlinearSlowModeResult(
        slow_modes=slow_modes,
        eigenvalues=fitted.eigenvalues,
        vamp2_score=vamp2_score,
        implied_timescales=timescales,
        timescale_admissible=admissible,
        spectral_gap=fitted.diagnostics.minimum_eigengap,
        valid=fitted.valid,
        status=fitted.status,
        backend=fitted,
        evidence=_koopman_evidence(data_id, plan.plan_id, route),
        data_id=data_id,
        plan_id=plan.plan_id,
        law_id=law.law_id,
        method=plan.method,
    )


def _lagged_edmd_trajectory(
    trajectory: TrajectoryData, lag: int, /
) -> tuple[TrajectoryData, TrajectoryTransitions]:
    transitions = trajectory.transitions(lag)
    if lag == 1:
        return trajectory, transitions
    event_rank = len(trajectory.state_layout.shape)
    time_axis = transitions.source_states.ndim - event_rank
    pair_states = jnp.stack(
        (transitions.source_states, transitions.target_states), axis=time_axis
    )
    pair_coords = jnp.stack(
        (transitions.source_coordinates, transitions.target_coordinates), axis=-1
    )
    flat_valid = transitions.valid.reshape((-1,))
    n_pairs = flat_valid.shape[0]
    flat_states = pair_states.reshape((n_pairs, 2) + trajectory.state_layout.shape)
    flat_coords = pair_coords.reshape((n_pairs, 2))
    flat_weights = transitions.weights.reshape((n_pairs,))
    default_coords = jnp.broadcast_to(
        jnp.asarray([0.0, 1.0], dtype=flat_coords.dtype)[None, :], (n_pairs, 2)
    )
    safe_coords = jnp.where(flat_valid[:, None], flat_coords, default_coords)
    state_mask = flat_valid.reshape((n_pairs, 1) + (1,) * event_rank)
    safe_states = jnp.where(state_mask, flat_states, jnp.zeros_like(flat_states))
    sample_valid = jnp.broadcast_to(flat_valid[:, None], (n_pairs, 2))
    sample_weights = jnp.broadcast_to(
        jnp.where(flat_valid, flat_weights, jnp.asarray(0.0, dtype=flat_weights.dtype))[
            :, None
        ],
        (n_pairs, 2),
    )
    paired = TrajectoryData(
        safe_coords,
        safe_states,
        state_layout=trajectory.state_layout,
        sample_valid=sample_valid,
        transition_valid=flat_valid[:, None],
        weights=sample_weights,
        case_axes=("pair",),
        source_id=f"{trajectory.source_id}:lag{lag}",
    )
    return paired, transitions


def _extract_edmd_result(
    trajectory: TrajectoryData,
    plan: NonlinearSlowModePlan,
    law: PhysicalLaw,
    data_id: str,
    library: AbstractFeatureLibrary | None,
    /,
) -> NonlinearSlowModeResult:
    lib = (
        PolynomialFeatureLibrary(
            trajectory.state_layout,
            degree=plan.polynomial_degree,
            include_bias=True,
        )
        if library is None
        else library
    )
    edmd_trajectory, transitions = _lagged_edmd_trajectory(trajectory, plan.lag)
    fitted = fit_edmd(
        edmd_trajectory,
        lib,
        ridge=plan.regularization,
        decoder_ridge=plan.regularization,
    )
    # Dense non-Hermitian left eigenfunctions in pure JAX (matching fit_edmd);
    # phydrax.linalg.eigen.general_eigensolve uses host SciPy QZ.
    evals, right_vecs = jnp.linalg.eig(fitted.feature_matrix.T)
    order = jnp.argsort(jnp.abs(evals))[::-1]
    n_keep = min(plan.n_modes, evals.shape[0])
    top_idx = order[:n_keep]
    top_evals = evals[top_idx]
    top_left_eigs = right_vecs[:, top_idx]

    safe_states = jnp.where(
        trajectory.sample_valid[..., None],
        trajectory.states,
        jnp.zeros_like(trajectory.states),
    )
    features = lib.evaluate(safe_states).values
    slow_modes = ein.contract(
        "...f,fm->...m",
        features.astype(top_left_eigs.dtype),
        top_left_eigs,
    )
    dts = transitions.target_coordinates - transitions.source_coordinates
    valid_dt = transitions.valid & jnp.isfinite(dts) & (dts > 0.0)
    count = jnp.maximum(jnp.sum(valid_dt), jnp.int32(1)).astype(jnp.float64)
    dt_mean = jnp.sum(jnp.where(valid_dt, dts, 0.0)) / count
    dt_min = jnp.min(jnp.where(valid_dt, dts, jnp.inf))
    dt_max = jnp.max(jnp.where(valid_dt, dts, -jnp.inf))
    uniform_dt = (jnp.sum(valid_dt) > 0) & (
        (dt_max - dt_min) <= 1.0e-6 * jnp.maximum(dt_mean, 1.0)
    )

    timescales, admissible = _implied_timescales_from_spectrum(
        top_evals, dt_mean, uniform_dt, fitted.valid
    )
    mags = jnp.abs(evals[order])
    if n_keep < mags.shape[0]:
        gaps = mags[:n_keep] - mags[1 : n_keep + 1]
    elif n_keep > 1:
        gaps = mags[:-1] - mags[1:]
    else:
        gaps = jnp.asarray([jnp.inf], dtype=mags.dtype)
    top_mags = jnp.abs(top_evals)
    has_unstable = jnp.any(top_mags > jnp.asarray(1.0 + 1.0e-7, dtype=top_mags.dtype))
    vamp2_score = jnp.where(
        has_unstable,
        jnp.asarray(jnp.nan, dtype=top_mags.dtype),
        jnp.sum(jnp.square(top_mags)),
    )
    return NonlinearSlowModeResult(
        slow_modes=slow_modes,
        eigenvalues=top_evals,
        vamp2_score=vamp2_score,
        implied_timescales=timescales,
        timescale_admissible=admissible,
        spectral_gap=jnp.min(gaps),
        valid=fitted.valid,
        status=fitted.status,
        backend=fitted,
        evidence=_koopman_evidence(data_id, plan.plan_id, "koopman-edmd"),
        data_id=data_id,
        plan_id=plan.plan_id,
        law_id=law.law_id,
        method="edmd",
    )


def _extract_variational_kinetic_result(
    trajectory: TrajectoryData,
    plan: NonlinearSlowModePlan,
    law: PhysicalLaw,
    data_id: str,
    library: AbstractFeatureLibrary | None,
    model: AbstractArrayModel | None,
    training_policy: VariationalKineticTrainingPolicy | None,
    key: PRNGKey | None,
    /,
) -> NonlinearSlowModeResult:
    if model is None or key is None:
        raise ValueError(
            "variational-kinetic slow-mode extraction requires both model and key."
        )
    if not isinstance(model, AbstractArrayModel):
        raise TypeError("model must implement AbstractArrayModel.")
    fitted = fit_variational_kinetic_model(
        model,
        trajectory,
        key,
        model_id=f"finance-vk:{data_id}",
        policy=training_policy,
        library=library,
        lag=plan.lag,
        n_modes=plan.n_modes,
        weighting=plan.weighting,
    )
    safe_states = jnp.where(
        trajectory.sample_valid[..., None],
        trajectory.states,
        jnp.zeros_like(trajectory.states),
    )
    slow_modes = fitted.transform(safe_states)
    kinetics = fitted.kinetics
    if isinstance(kinetics, VAMPResult):
        eigenvalues = kinetics.diagnostics.singular_values
        vamp2_score = kinetics.diagnostics.score
        spectral_gap = kinetics.diagnostics.minimum_singular_gap
        timescales, admissible = _implied_timescales_from_spectrum(
            eigenvalues,
            kinetics.diagnostics.lag.physical_lag_mean,
            kinetics.diagnostics.lag.uniform_physical_lag,
            fitted.valid,
        )
    else:
        eigenvalues = kinetics.eigenvalues
        vamp2_score = jnp.sum(jnp.square(jnp.abs(eigenvalues)))
        spectral_gap = kinetics.diagnostics.minimum_eigengap
        timescales, admissible = kinetics.implied_timescales()
    return NonlinearSlowModeResult(
        slow_modes=slow_modes,
        eigenvalues=eigenvalues,
        vamp2_score=vamp2_score,
        implied_timescales=timescales,
        timescale_admissible=admissible,
        spectral_gap=spectral_gap,
        valid=fitted.valid,
        status=fitted.status,
        backend=fitted,
        evidence=_koopman_evidence(data_id, plan.plan_id, "koopman-variational-kinetic"),
        data_id=data_id,
        plan_id=plan.plan_id,
        law_id=law.law_id,
        method="variational-kinetic",
    )


@checked
def fit_koopman_slow_modes(
    states: ArrayLike | TrajectoryData,
    plan: NonlinearSlowModePlan,
    law: PhysicalLaw,
    /,
    *,
    times: ArrayLike | None = None,
    valid_mask: ArrayLike | None = None,
    data_id: str = "trajectory",
    library: AbstractFeatureLibrary | None = None,
    model: AbstractArrayModel | None = None,
    training_policy: VariationalKineticTrainingPolicy | None = None,
    key: PRNGKey | None = None,
) -> NonlinearSlowModeResult:
    """Extract nonlinear slow modes via VAMP, EDMD, TICA, VAC, or variational kinetics."""
    resolved_data = _nonempty_token(data_id, "data_id")
    trajectory = _as_trajectory_data(states, times, valid_mask, resolved_data)
    if plan.delays:
        trajectory = delay_embed(trajectory, plan.delays)
    match plan.method:
        case "vamp":
            return _extract_vamp_result(trajectory, plan, law, resolved_data, library)
        case "tica" | "vac":
            return _extract_vac_or_tica_result(
                trajectory, plan, law, resolved_data, library
            )
        case "edmd":
            return _extract_edmd_result(trajectory, plan, law, resolved_data, library)
        case "variational-kinetic":
            return _extract_variational_kinetic_result(
                trajectory, plan, law, resolved_data, library, model, training_policy, key
            )
        case _:
            assert_never(plan.method)


# ---------------------------------------------------------------------------
# 2. Weak-SINDy Governing-Equation Discovery
# ---------------------------------------------------------------------------


@final
class WeakSINDyDynamicsDefinition(StrictModule):
    """Declared Weak-SINDy integral-test governing-equation discovery specification."""

    polynomial_degree: int = eqx.field(static=True)
    include_bias: bool = eqx.field(static=True)
    window_size: int = eqx.field(static=True)
    stride: int = eqx.field(static=True)
    test_orders: tuple[int, ...] = eqx.field(static=True)
    quadrature: WindowQuadrature = eqx.field(static=True)
    threshold: float = eqx.field(static=True)
    threshold_space: ThresholdSpace = eqx.field(static=True)
    ridge: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        polynomial_degree: int = 2,
        include_bias: bool = True,
        window_size: int = 16,
        stride: int = 4,
        test_orders: Sequence[int] = (2, 3),
        quadrature: WindowQuadrature = "trapezoid",
        threshold: float = 0.05,
        threshold_space: ThresholdSpace = "physical",
        ridge: float = 1.0e-6,
        max_iterations: int = 20,
    ) -> None:
        degree = _positive_int(polynomial_degree, "polynomial_degree")
        win = _positive_int(window_size, "window_size")
        st = _positive_int(stride, "stride")
        orders = tuple(_positive_int(order, "test_orders") for order in test_orders)
        if not orders or len(set(orders)) != len(orders):
            raise ValueError(
                "test_orders must be a non-empty sequence of unique positive ints."
            )
        quad = parse(quadrature, WindowQuadrature, "quadrature")
        thresh = _nonnegative_float(threshold, "threshold")
        resolved_space = parse(threshold_space, ThresholdSpace, "threshold_space")
        reg = _nonnegative_float(ridge, "ridge")
        iters = _positive_int(max_iterations, "max_iterations")
        self.polynomial_degree = degree
        self.include_bias = bool(include_bias)
        self.window_size = win
        self.stride = st
        self.test_orders = orders
        self.quadrature = quad
        self.threshold = thresh
        self.threshold_space = resolved_space
        self.ridge = reg
        self.max_iterations = iters
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-weak-sindy-definition",
                "polynomial_degree": degree,
                "include_bias": bool(include_bias),
                "window_size": win,
                "stride": st,
                "test_orders": orders,
                "quadrature": quad,
                "threshold": thresh,
                "threshold_space": resolved_space,
                "ridge": reg,
                "max_iterations": iters,
            }
        )


@final
class WeakSINDyDynamicsResult(StrictModule):
    """Sparse governing equations discovered via Weak-SINDy with evidence binding."""

    sindy_result: SINDyResult
    coefficients: Array
    support: Array
    equations: tuple[str, ...] = eqx.field(static=True)
    valid: Array
    status: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def fit_weak_sindy_financial_dynamics(
    states: ArrayLike | TrajectoryData,
    definition: WeakSINDyDynamicsDefinition,
    law: PhysicalLaw,
    /,
    *,
    times: ArrayLike | None = None,
    valid_mask: ArrayLike | None = None,
    data_id: str = "trajectory",
    library: AbstractFeatureLibrary | None = None,
    regressor: AbstractSparseRegression | None = None,
) -> WeakSINDyDynamicsResult:
    """Discover sparse continuous-time governing equations via Weak-SINDy."""
    resolved_data = _nonempty_token(data_id, "data_id")
    trajectory = _as_trajectory_data(states, times, valid_mask, resolved_data)
    lib = (
        PolynomialFeatureLibrary(
            trajectory.state_layout,
            degree=definition.polynomial_degree,
            include_bias=definition.include_bias,
        )
        if library is None
        else library
    )
    formulation = WeakSINDyFormulation(
        window_size=definition.window_size,
        stride=definition.stride,
        test_orders=definition.test_orders,
        quadrature=definition.quadrature,
    )
    problem = SINDyProblem(data=trajectory, library=lib, formulation=formulation)
    reg = (
        SequentialThresholdedLeastSquares(
            definition.threshold,
            ridge=definition.ridge,
            max_iterations=definition.max_iterations,
            threshold_space=definition.threshold_space,
        )
        if regressor is None
        else regressor
    )
    sindy_res = fit_sindy(problem, reg)
    equations = sindy_res.render_equations()
    return WeakSINDyDynamicsResult(
        sindy_result=sindy_res,
        coefficients=sindy_res.coefficients,
        support=sindy_res.support,
        equations=equations,
        valid=sindy_res.valid,
        status=sindy_res.status,
        evidence=_koopman_evidence(resolved_data, definition.definition_id, "weak-sindy"),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 3. Exact Pure-JAX Hayashi–Yoshida Asynchronous Covariance Estimator
# ---------------------------------------------------------------------------


@final
class HayashiYoshidaResult(StrictModule):
    """Exact asynchronous overlapping-interval covariance and overlap diagnostics."""

    covariance: Array
    correlation: Array
    overlap_counts: Array
    active_interval_counts: Array
    minimum_eigenvalue: Array
    is_psd: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


def _as_int64_timestamps(
    values: ArrayLike, mask: Array, name: str, /
) -> tuple[Array, Array]:
    """Preserve exact int64 nanosecond timestamps without float64 precision loss."""
    raw = jnp.asarray(values)
    if raw.dtype == jnp.dtype(jnp.bool_) or jnp.issubdtype(
        raw.dtype, jnp.complexfloating
    ):
        raise TypeError(f"{name} must be integer or real-valued nanosecond timestamps.")
    if raw.shape != mask.shape:
        raise ValueError(f"{name} must match values shape.")
    if jnp.issubdtype(raw.dtype, jnp.integer):
        return raw.astype(jnp.int64), jnp.ones((raw.shape[0],), dtype=jnp.bool_)
    finite_ok = jnp.all((~mask) | jnp.isfinite(raw), axis=-1)
    safe = jnp.where(mask & jnp.isfinite(raw), raw, jnp.asarray(0.0, dtype=raw.dtype))
    return jnp.rint(safe).astype(jnp.int64), finite_ok


def _compact_level_intervals(
    values: Array, times: Array, valid_mask: Array, /
) -> tuple[Array, Array, Array, Array, Array]:
    """Pack masked level series into contiguous strictly-ordered int64 intervals per asset."""
    i64_min = jnp.asarray(jnp.iinfo(jnp.int64).min, dtype=jnp.int64)
    any_valid = jnp.any(valid_mask)
    global_max_time = jnp.max(jnp.where(valid_mask, times, i64_min))
    pad_time = jnp.where(any_valid, global_max_time + jnp.int64(1), jnp.int64(1))

    def compact_one(
        vals: Array, ts: Array, mask: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        order = jnp.argsort(~mask, stable=True)
        sorted_vals = vals[order]
        sorted_ts = ts[order]
        sorted_mask = mask[order]
        interval_valid = sorted_mask[:-1] & sorted_mask[1:]
        starts = sorted_ts[:-1]
        ends = sorted_ts[1:]
        increments = jnp.where(
            interval_valid,
            sorted_vals[1:] - sorted_vals[:-1],
            jnp.asarray(0.0, dtype=vals.dtype),
        )
        ordered_ok = jnp.all((~interval_valid) | (ends > starts))
        finite_ok = jnp.all((~sorted_mask) | jnp.isfinite(sorted_vals))
        padded_starts = jnp.where(interval_valid, starts, pad_time)
        padded_ends = jnp.where(interval_valid, ends, pad_time)
        return (
            padded_starts,
            padded_ends,
            increments,
            interval_valid,
            ordered_ok & finite_ok,
        )

    return jax.vmap(compact_one)(values, times, valid_mask)


def _compact_increment_intervals(
    increments: Array,
    starts: Array,
    ends: Array,
    valid_mask: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pack masked precomputed return intervals into contiguous ordered int64 slots."""
    i64_min = jnp.asarray(jnp.iinfo(jnp.int64).min, dtype=jnp.int64)
    any_valid = jnp.any(valid_mask)
    global_max_time = jnp.max(jnp.where(valid_mask, ends, i64_min))
    pad_time = jnp.where(any_valid, global_max_time + jnp.int64(1), jnp.int64(1))

    def compact_one(
        incs: Array, s: Array, e: Array, mask: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        order = jnp.argsort(~mask, stable=True)
        sorted_inc = incs[order]
        sorted_s = s[order]
        sorted_e = e[order]
        sorted_mask = mask[order]
        clean_inc = jnp.where(sorted_mask, sorted_inc, jnp.asarray(0.0, dtype=incs.dtype))
        interval_ok = jnp.all((~sorted_mask) | (sorted_e > sorted_s))
        monotone_ok = jnp.all(
            (~(sorted_mask[:-1] & sorted_mask[1:])) | (sorted_s[1:] >= sorted_e[:-1])
        )
        finite_ok = jnp.all((~sorted_mask) | jnp.isfinite(sorted_inc))
        padded_s = jnp.where(sorted_mask, sorted_s, pad_time)
        padded_e = jnp.where(sorted_mask, sorted_e, pad_time)
        return (
            padded_s,
            padded_e,
            clean_inc,
            sorted_mask,
            interval_ok & monotone_ok & finite_ok,
        )

    return jax.vmap(compact_one)(increments, starts, ends, valid_mask)


def _hayashi_yoshida_pair(
    starts_a: Array,
    ends_a: Array,
    inc_a: Array,
    valid_a: Array,
    starts_b: Array,
    ends_b: Array,
    inc_b: Array,
    active_count_b: Array,
    /,
) -> tuple[Array, Array]:
    """Exact O(M log M) overlapping-interval covariance via int64 searchsorted."""
    zero = jnp.zeros((1,), dtype=inc_b.dtype)
    prefix_b = jnp.concatenate((zero, jnp.cumsum(inc_b)), axis=0)
    # Interval j of b overlaps (s_a, e_a] iff e_b[j] > s_a and s_b[j] < e_a.
    j_lo = jnp.minimum(
        jnp.searchsorted(ends_b, starts_a, side="right").astype(jnp.int32),
        active_count_b,
    )
    j_hi = jnp.minimum(
        jnp.searchsorted(starts_b, ends_a, side="left").astype(jnp.int32),
        active_count_b,
    )
    j_hi = jnp.maximum(j_hi, j_lo)
    overlapping_sum_b = prefix_b[j_hi] - prefix_b[j_lo]
    cov_ab = jnp.sum(
        jnp.where(
            valid_a,
            inc_a * overlapping_sum_b,
            jnp.asarray(0.0, dtype=inc_a.dtype),
        )
    )
    count_ab = jnp.sum(
        jnp.where(valid_a, j_hi - j_lo, jnp.int32(0)),
        dtype=jnp.int32,
    )
    return cov_ab, count_ab


@checked
def estimate_hayashi_yoshida_covariance(
    values: ArrayLike,
    event_times_ns: ArrayLike,
    valid_mask: ArrayLike,
    law: PhysicalLaw,
    /,
    *,
    input_kind: HayashiYoshidaInputKind = "levels",
    interval_start_ns: ArrayLike | None = None,
    data_id: str = "asynchronous-stream",
) -> HayashiYoshidaResult:
    """Compute exact pure-JAX Hayashi–Yoshida asynchronous covariance over overlapping intervals."""
    resolved_kind = parse(input_kind, HayashiYoshidaInputKind, "input_kind")
    resolved_data = _nonempty_token(data_id, "data_id")
    val_arr = jnp.asarray(values, dtype=jnp.float64)
    mask_arr = jnp.asarray(valid_mask, dtype=jnp.bool_)
    if val_arr.ndim != 2 or val_arr.shape[0] < 1 or val_arr.shape[1] < 2:
        raise ValueError(
            "values must have shape (num_assets, capacity) with capacity >= 2."
        )
    if mask_arr.shape != val_arr.shape:
        raise ValueError("event_times_ns and valid_mask must match values shape.")
    time_arr, time_finite = _as_int64_timestamps(
        event_times_ns, mask_arr, "event_times_ns"
    )

    match resolved_kind:
        case "levels":
            if interval_start_ns is not None:
                raise ValueError(
                    "interval_start_ns is only valid when input_kind='increments'."
                )
            starts, ends, incs, inc_valid, asset_ok = _compact_level_intervals(
                val_arr, time_arr, mask_arr
            )
            asset_ok = asset_ok & time_finite
        case "increments":
            if interval_start_ns is None:
                raise ValueError(
                    "interval_start_ns is required when input_kind='increments'."
                )
            start_arr, start_finite = _as_int64_timestamps(
                interval_start_ns, mask_arr, "interval_start_ns"
            )
            starts, ends, incs, inc_valid, asset_ok = _compact_increment_intervals(
                val_arr, start_arr, time_arr, mask_arr
            )
            asset_ok = asset_ok & time_finite & start_finite
        case _:
            assert_never(resolved_kind)

    active_intervals = jnp.sum(inc_valid, axis=-1, dtype=jnp.int32)

    def row_pairs(s_a: Array, e_a: Array, i_a: Array, v_a: Array) -> tuple[Array, Array]:
        return jax.vmap(
            lambda s_b, e_b, i_b, cnt_b: _hayashi_yoshida_pair(
                s_a, e_a, i_a, v_a, s_b, e_b, i_b, cnt_b
            )
        )(starts, ends, incs, active_intervals)

    raw_cov, overlap_counts = jax.vmap(row_pairs)(starts, ends, incs, inc_valid)
    covariance = jnp.asarray(0.5, dtype=jnp.float64) * (raw_cov + raw_cov.T)
    diag = jnp.diag(covariance)
    positive_diag = diag > jnp.asarray(0.0, dtype=jnp.float64)
    safe_std = jnp.sqrt(
        jnp.where(positive_diag, diag, jnp.asarray(1.0, dtype=jnp.float64))
    )
    denom = safe_std[:, None] * safe_std[None, :]
    correlation = jnp.where(
        positive_diag[:, None] & positive_diag[None, :],
        covariance / denom,
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    eye_mask = jnp.eye(covariance.shape[0], dtype=jnp.bool_)
    correlation = jnp.where(
        eye_mask & positive_diag[:, None],
        jnp.asarray(1.0, dtype=jnp.float64),
        correlation,
    )
    cov_spec = HermitianSpectrum(covariance)
    min_eval = cov_spec.minimum_eigenvalue
    is_psd = min_eval >= jnp.asarray(-1.0e-12, dtype=jnp.float64)
    valid = (
        jnp.all(asset_ok)
        & jnp.all(active_intervals >= 1)
        & cov_spec.valid
        & jnp.all(jnp.isfinite(covariance))
    )
    return HayashiYoshidaResult(
        covariance=covariance,
        correlation=correlation,
        overlap_counts=overlap_counts,
        active_interval_counts=active_intervals,
        minimum_eigenvalue=min_eval,
        is_psd=is_psd,
        valid=valid,
        evidence=_koopman_evidence(
            resolved_data,
            canonical_fingerprint(
                {"kind": "hayashi-yoshida", "input_kind": resolved_kind}
            ),
            "hayashi-yoshida-asynchronous",
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 4. Non-Negative Parzen Realized Kernel Estimator (BN-HLS 2008/2009)
# ---------------------------------------------------------------------------


@final
class RealizedKernelResult(StrictModule):
    """Guaranteed non-negative Parzen-kernel realized variance/covariance estimate."""

    realized_kernel: Array
    realized_variance: Array
    noise_variance_estimate: Array
    bandwidth: Array
    active_count: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


def _parzen_weight(x: Array, /) -> Array:
    abs_x = jnp.abs(x)
    half = jnp.asarray(0.5, dtype=x.dtype)
    one = jnp.asarray(1.0, dtype=x.dtype)
    zero = jnp.asarray(0.0, dtype=x.dtype)
    inner = (
        one
        - jnp.asarray(6.0, dtype=x.dtype) * abs_x * abs_x
        + jnp.asarray(6.0, dtype=x.dtype) * abs_x * abs_x * abs_x
    )
    outer = jnp.asarray(2.0, dtype=x.dtype) * jnp.power(one - abs_x, 3)
    return jnp.where(abs_x <= half, inner, jnp.where(abs_x <= one, outer, zero))


def _auto_parzen_bandwidth(
    returns_2d: Array, valid_mask: Array, active_count: Array, max_lag: int, /
) -> tuple[Array, Array]:
    """Plug-in BN-HLS Parzen bandwidth H* = c* xi^(4/5) n^(3/5) in pure JAX."""
    # returns_2d has shape (T, N) with missing/padded slots zero-masked in place.
    steps, assets = returns_2d.shape
    pair_valid = valid_mask[1:] & valid_mask[:-1]
    # Scalar trace autocovariances across assets for multivariate consistency.
    gamma0 = jnp.sum(jnp.square(returns_2d))
    gamma1 = jnp.sum(
        jnp.where(pair_valid[:, None], returns_2d[1:] * returns_2d[:-1], 0.0)
    )
    n_pairs = jnp.maximum(jnp.sum(pair_valid, dtype=jnp.int32), jnp.int32(1)).astype(
        jnp.float64
    )
    n_float = jnp.maximum(active_count, jnp.int32(1)).astype(jnp.float64)
    # Oomen/BN-HLS microstructure noise variance estimate from negative lag-1 autocovariance.
    omega2 = jnp.maximum(-gamma1 / n_pairs, jnp.asarray(0.0, dtype=jnp.float64))
    # Coarse subsampled realized variance scaled by active_count (not padded capacity).
    block_size = jnp.maximum(active_count // jnp.int32(20), jnp.int32(1))
    num_blocks = jnp.maximum(active_count // block_size, jnp.int32(1))
    max_blocks = min(steps, 40)
    active_rank = jnp.cumsum(valid_mask.astype(jnp.int32)) - jnp.int32(1)
    block_idx = active_rank // block_size
    in_full_block = valid_mask & (block_idx < num_blocks)
    safe_bidx = jnp.where(
        in_full_block,
        jnp.minimum(block_idx, jnp.int32(max_blocks - 1)),
        jnp.int32(0),
    )
    coarse_returns = (
        jnp.zeros((max_blocks, assets), dtype=jnp.float64)
        .at[safe_bidx]
        .add(
            jnp.where(
                in_full_block[:, None],
                returns_2d,
                jnp.asarray(0.0, dtype=jnp.float64),
            )
        )
    )
    iv_coarse = jnp.sum(jnp.square(coarse_returns))
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    iv_scale = jnp.maximum(
        iv_coarse, jnp.maximum(gamma0 * jnp.asarray(0.1, dtype=jnp.float64), tiny)
    )
    xi_sq = omega2 / iv_scale
    raw_h = (
        jnp.asarray(_PARZEN_BANDWIDTH_CONSTANT, dtype=jnp.float64)
        * jnp.power(xi_sq, 0.4)
        * jnp.power(n_float, 0.6)
    )
    h_int = jnp.clip(
        jnp.floor(raw_h).astype(jnp.int32),
        jnp.int32(1),
        jnp.minimum(
            jnp.int32(max_lag), jnp.maximum(active_count - jnp.int32(1), jnp.int32(1))
        ),
    )
    return h_int, omega2


@checked
def estimate_realized_kernel(
    returns: ArrayLike,
    law: PhysicalLaw,
    /,
    *,
    bandwidth: int | None = None,
    max_bandwidth: int = 64,
    valid_mask: ArrayLike | None = None,
    data_id: str = "high-frequency-returns",
) -> RealizedKernelResult:
    """Estimate non-negative Parzen-kernel realized variance or covariance (pure JAX)."""
    resolved_data = _nonempty_token(data_id, "data_id")
    arr = jnp.asarray(returns, dtype=jnp.float64)
    is_scalar = arr.ndim == 1
    if arr.ndim == 1:
        r_mat = arr[:, None]
    elif arr.ndim == 2:
        r_mat = arr.T  # Input (N, T) -> internal (T, N)
    else:
        raise ValueError("returns must have shape (T,) or (num_assets, T).")
    steps, assets = r_mat.shape
    if steps < 2 or assets < 1:
        raise ValueError("returns requires at least two time steps.")
    if valid_mask is None:
        mask = jnp.ones((steps,), dtype=jnp.bool_)
    else:
        mask_raw = jnp.asarray(valid_mask, dtype=jnp.bool_)
        if mask_raw.ndim == 2:
            if mask_raw.shape != (assets, steps):
                raise ValueError("2D valid_mask must have shape (num_assets, T).")
            mask = jnp.all(mask_raw, axis=0)
        elif mask_raw.shape == (steps,):
            mask = mask_raw
        else:
            raise ValueError("valid_mask must have shape (T,) or (num_assets, T).")

    # Zero-mask invalid bars in place without compacting across missing-bar gaps,
    # preserving true physical lags and Parzen kernel positive semidefiniteness.
    clean_r = jnp.where(mask[:, None], r_mat, jnp.asarray(0.0, dtype=jnp.float64))
    active_count = jnp.sum(mask, dtype=jnp.int32)

    if bandwidth is not None:
        bw_static = _nonnegative_int(bandwidth, "bandwidth")
        max_lag = min(bw_static, steps - 1)
        h_eff = jnp.minimum(
            jnp.int32(max_lag),
            jnp.maximum(active_count - jnp.int32(1), jnp.int32(0)),
        )
        _, omega2 = _auto_parzen_bandwidth(clean_r, mask, active_count, max(1, max_lag))
    else:
        cap = _positive_int(max_bandwidth, "max_bandwidth")
        max_lag = min(cap, steps - 1)
        h_eff, omega2 = _auto_parzen_bandwidth(clean_r, mask, active_count, max_lag)

    gamma0 = clean_r.T @ clean_r
    h_denom = (h_eff + jnp.int32(1)).astype(jnp.float64)

    def lag_step(h: Array, acc: Array) -> Array:
        # Roll returns and mask out wrap-around terms cleanly for static-shape XLA.
        shifted = jnp.roll(clean_r, shift=h, axis=0)
        valid_lag = jnp.arange(steps, dtype=jnp.int32) >= h
        masked_shifted = jnp.where(
            valid_lag[:, None], shifted, jnp.asarray(0.0, dtype=jnp.float64)
        )
        gamma_h = clean_r.T @ masked_shifted
        weight = _parzen_weight(h.astype(jnp.float64) / h_denom)
        active_h = h <= h_eff
        contrib = jnp.where(
            active_h,
            weight * (gamma_h + gamma_h.T),
            jnp.zeros_like(gamma0),
        )
        return acc + contrib

    rk_mat = jax.lax.fori_loop(1, max_lag + 1, lag_step, gamma0)
    rk_mat = jnp.asarray(0.5, dtype=jnp.float64) * (rk_mat + rk_mat.T)
    rk_out = rk_mat[0, 0] if is_scalar else rk_mat
    rv_out = gamma0[0, 0] if is_scalar else gamma0
    finite_r = jnp.all((~mask[:, None]) | jnp.isfinite(r_mat))
    valid = finite_r & (active_count >= 2) & jnp.all(jnp.isfinite(rk_mat))
    return RealizedKernelResult(
        realized_kernel=rk_out,
        realized_variance=rv_out,
        noise_variance_estimate=omega2,
        bandwidth=h_eff,
        active_count=active_count,
        valid=valid,
        evidence=_koopman_evidence(
            resolved_data,
            canonical_fingerprint(
                {
                    "kind": "parzen-realized-kernel",
                    "bandwidth": bandwidth,
                    "max_lag": max_lag,
                }
            ),
            "bn-hls-parzen-realized-kernel",
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 5. Nonuniform Multitaper & RKHS Cross-Spectrum / Phase / Lead-Lag Estimation
# ---------------------------------------------------------------------------


@final
class NonuniformCrossSpectrumDefinition(StrictModule):
    """Declared irregular-time spectral coherence and lead-lag analysis route."""

    grid_size: int = eqx.field(static=True)
    time_bandwidth: float = eqx.field(static=True)
    taper_count: int | None = eqx.field(static=True)
    rkhs_max_atoms: int = eqx.field(static=True)
    rkhs_stopping_snr: float = eqx.field(static=True)
    include_rkhs: bool = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        grid_size: int = 128,
        time_bandwidth: float = 3.0,
        taper_count: int | None = None,
        rkhs_max_atoms: int = 6,
        rkhs_stopping_snr: float = 3.0,
        include_rkhs: bool = True,
    ) -> None:
        size = _positive_int(grid_size, "grid_size")
        if size < 8:
            raise ValueError("grid_size must be at least 8.")
        nw = _positive_float(time_bandwidth, "time_bandwidth")
        tapers = (
            None if taper_count is None else _positive_int(taper_count, "taper_count")
        )
        atoms = _positive_int(rkhs_max_atoms, "rkhs_max_atoms")
        snr = _nonnegative_float(rkhs_stopping_snr, "rkhs_stopping_snr")
        self.grid_size = size
        self.time_bandwidth = nw
        self.taper_count = tapers
        self.rkhs_max_atoms = atoms
        self.rkhs_stopping_snr = snr
        self.include_rkhs = bool(include_rkhs)
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-nonuniform-cross-spectrum-definition",
                "grid_size": size,
                "time_bandwidth": nw,
                "taper_count": tapers,
                "rkhs_max_atoms": atoms,
                "rkhs_stopping_snr": snr,
                "include_rkhs": bool(include_rkhs),
            }
        )


@final
class NonuniformCrossSpectrumResult(StrictModule):
    """Irregular-time multitaper cross-spectrum, coherence, phase/lead-lag, and RKHS atoms."""

    grid_times: Array
    left_resampled: Array
    right_resampled: Array
    frequencies: Array
    left_spectrum: MultitaperSpectrumResult
    right_spectrum: MultitaperSpectrumResult
    cross_spectrum: Array
    coherence: Array
    phase_rad: Array
    dominant_frequency: Array
    dominant_coherence: Array
    dominant_phase_rad: Array
    estimated_lead_lag: Array
    left_rkhs: RKHSSpectralResult | None
    right_rkhs: RKHSSpectralResult | None
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


def _extract_valid_series(
    times: ArrayLike, values: ArrayLike, mask: ArrayLike | None, name: str, /
) -> tuple[Array, Array]:
    t_host = np.asarray(times, dtype=np.float64)
    v_host = np.asarray(values, dtype=np.float64)
    if t_host.ndim != 1 or v_host.shape != t_host.shape or t_host.shape[0] < 2:
        raise ValueError(
            f"{name} times and values must be aligned 1D vectors of length >= 2."
        )
    if mask is not None:
        m_host = np.asarray(mask, dtype=np.bool_)
        if m_host.shape != t_host.shape:
            raise ValueError(f"{name} valid_mask must match times length.")
        t_host = t_host[m_host]
        v_host = v_host[m_host]
    if t_host.shape[0] < 2:
        raise ValueError(f"{name} requires at least two valid timestamps.")
    if not bool(np.all(np.isfinite(t_host))):
        raise ValueError(f"{name} timestamps must be finite.")
    if bool(np.any(np.diff(t_host) <= 0.0)):
        raise ValueError(f"{name} timestamps must be strictly increasing.")
    return jnp.asarray(t_host, dtype=jnp.float64), jnp.asarray(v_host, dtype=jnp.float64)


@checked
def estimate_nonuniform_cross_spectrum(
    left_times: ArrayLike,
    left_values: ArrayLike,
    right_times: ArrayLike,
    right_values: ArrayLike,
    definition: NonuniformCrossSpectrumDefinition,
    law: PhysicalLaw,
    /,
    *,
    data_id: str = "nonuniform-pair",
    left_valid_mask: ArrayLike | None = None,
    right_valid_mask: ArrayLike | None = None,
) -> NonuniformCrossSpectrumResult:
    """Estimate irregular-time multitaper coherence, phase/lead-lag, and RKHS spectra."""
    resolved_data = _nonempty_token(data_id, "data_id")
    t_left, v_left = _extract_valid_series(
        left_times, left_values, left_valid_mask, "left"
    )
    t_right, v_right = _extract_valid_series(
        right_times, right_values, right_valid_mask, "right"
    )
    t_start = jnp.maximum(t_left[0], t_right[0])
    t_end = jnp.minimum(t_left[-1], t_right[-1])
    if not bool(jnp.isfinite(t_start) & jnp.isfinite(t_end) & (t_end > t_start)):
        raise ValueError(
            "Left and right nonuniform streams must have a positive overlap."
        )

    grid_times = jnp.linspace(t_start, t_end, definition.grid_size, dtype=jnp.float64)
    spacing = float(grid_times[1] - grid_times[0])
    left_raw = resample_nonuniform(t_left, v_left, grid_times)
    right_raw = resample_nonuniform(t_right, v_right, grid_times)
    left_centered = left_raw - jnp.mean(left_raw)
    right_centered = right_raw - jnp.mean(right_raw)

    left_mt = multitaper_spectrum(
        left_centered,
        time_bandwidth=definition.time_bandwidth,
        taper_count=definition.taper_count,
        sample_spacing=spacing,
    )
    right_mt = multitaper_spectrum(
        right_centered,
        time_bandwidth=definition.time_bandwidth,
        taper_count=definition.taper_count,
        sample_spacing=spacing,
    )
    frequencies, cross_spec, coherence = cross_spectrum_and_coherence(
        left_centered,
        right_centered,
        time_bandwidth=definition.time_bandwidth,
        taper_count=definition.taper_count,
        sample_spacing=spacing,
    )
    phase_rad = jnp.angle(cross_spec)
    # Identify dominant coherent positive frequency weighted by cross-spectral power.
    score = coherence[1:] * jnp.abs(cross_spec[1:])
    peak_offset = jnp.argmax(score) + jnp.int32(1)
    dom_freq = frequencies[peak_offset]
    dom_coh = coherence[peak_offset]
    dom_phase = phase_rad[peak_offset]
    two_pi = jnp.asarray(2.0 * math.pi, dtype=jnp.float64)
    lead_lag = jnp.where(
        dom_freq > 0.0,
        dom_phase / (two_pi * jnp.where(dom_freq > 0.0, dom_freq, 1.0)),
        jnp.asarray(0.0, dtype=jnp.float64),
    )

    left_rkhs: RKHSSpectralResult | None = None
    right_rkhs: RKHSSpectralResult | None = None
    valid = (
        jnp.all(jnp.isfinite(left_centered))
        & jnp.all(jnp.isfinite(right_centered))
        & jnp.all(jnp.isfinite(coherence))
        & jnp.isfinite(lead_lag)
    )
    if definition.include_rkhs:
        rkhs_plan = RKHSSpectralPlan(
            (definition.grid_size,),
            max_atoms=definition.rkhs_max_atoms,
            stopping_snr=definition.rkhs_stopping_snr,
        )
        left_rkhs = estimate_rkhs_spectrum(rkhs_plan, left_centered)
        right_rkhs = estimate_rkhs_spectrum(rkhs_plan, right_centered)
        valid = valid & left_rkhs.successful & right_rkhs.successful

    return NonuniformCrossSpectrumResult(
        grid_times=grid_times,
        left_resampled=left_centered,
        right_resampled=right_centered,
        frequencies=frequencies,
        left_spectrum=left_mt,
        right_spectrum=right_mt,
        cross_spectrum=cross_spec,
        coherence=coherence,
        phase_rad=phase_rad,
        dominant_frequency=dom_freq,
        dominant_coherence=dom_coh,
        dominant_phase_rad=dom_phase,
        estimated_lead_lag=lead_lag,
        left_rkhs=left_rkhs,
        right_rkhs=right_rkhs,
        valid=valid,
        evidence=_koopman_evidence(
            resolved_data,
            definition.definition_id,
            "nonuniform-multitaper-rkhs-cross-spectrum",
        ),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


__all__ = [
    "HayashiYoshidaInputKind",
    "HayashiYoshidaResult",
    "NonlinearSlowModePlan",
    "NonlinearSlowModeResult",
    "NonuniformCrossSpectrumDefinition",
    "NonuniformCrossSpectrumResult",
    "RealizedKernelResult",
    "SlowModeMethod",
    "WeakSINDyDynamicsDefinition",
    "WeakSINDyDynamicsResult",
    "estimate_hayashi_yoshida_covariance",
    "estimate_nonuniform_cross_spectrum",
    "estimate_realized_kernel",
    "fit_koopman_slow_modes",
    "fit_weak_sindy_financial_dynamics",
]
