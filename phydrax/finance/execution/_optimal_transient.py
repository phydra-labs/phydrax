#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Multi-asset transient-impact optimal execution and partial-information LQG control."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from math import isfinite
from operator import index
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._bounds import Bounds
from ..._dtype_names import inexact_result_type
from ..._strict import StrictModule
from ...control.games._information import GaussianBelief
from ...control.stochastic._belief_lqg import (
    BeliefFeedbackPolicy,
    CentralizedLQGProblem,
    CentralizedLQGResult,
    finite_horizon_centralized_lqg,
)
from ...dynamics._grid import TimeGrid
from ...linalg import (
    FailurePolicy,
    HermitianSpectrum,
)
from ...optim import (
    AbstractConvexCone,
    ClarabelInteriorPoint,
    ConicProgram,
    ConvexProgramResult,
    ConvexProgramStatus,
    ConvexSolvePolicy,
    ConvexTermination,
    DensePrimalDualQP,
    NonnegativeCone,
    PowerCone,
    ProductCone,
    QuadraticProgram,
    solve_conic_program,
    solve_quadratic_program,
    ZeroCone,
)
from ...typing import checked, parse
from ..core import PhysicalLaw
from ._impact import ObizhaevaWangModel, TransientPropagatorModel


type ExecutionSolverBackend = Literal["auto", "dense_qp", "clarabel"]
type TerminalInventoryMode = Literal["hard", "soft"]
type TransientExecutionModel = (
    MultiAssetTransientPropagator | TransientPropagatorModel | ObizhaevaWangModel
)

_MANIPULATION_SCOPE = "supplied-grid-multi-asset-causal-cost-kernel-only"
_EXECUTION_SCOPE = "supplied-propagator-finite-grid-optimal-execution-candidate-only"
_PARTIAL_INFO_SCOPE = "linear-gaussian-belief-execution-reference-candidate-only"


class ManipulationCertificateStatus(IntEnum):
    """Fail-closed status codes for multi-asset no-price-manipulation audits."""

    MANIPULATION_FREE = 0
    ASYMMETRIC_KERNEL = 1
    INDEFINITE_KERNEL = 2
    NONFINITE_KERNEL = 3


def _identifier(value: str, owner: str, /) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{owner} must be a non-empty string.")
    return value


def _asset_identifiers(
    values: Sequence[str] | None,
    count: int,
    /,
) -> tuple[str, ...]:
    if values is None:
        return tuple(f"asset_{position}" for position in range(count))
    if isinstance(values, (str, bytes)):
        raise TypeError("asset_ids must be a sequence of non-empty strings.")
    resolved = tuple(_identifier(item, "asset_ids") for item in values)
    if len(resolved) != count:
        raise ValueError(f"asset_ids must contain exactly {count} entries.")
    if len(set(resolved)) != len(resolved):
        raise ValueError("asset_ids entries must be unique.")
    return resolved


def _finite_float(value: float, owner: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{owner} must be a real float, not a boolean.")
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{owner} must be finite.")
    return resolved


def _nonnegative_float(value: float, owner: str, /) -> float:
    resolved = _finite_float(value, owner)
    if resolved < 0.0:
        raise ValueError(f"{owner} must be nonnegative.")
    return resolved


def _positive_float(value: float, owner: str, /) -> float:
    resolved = _finite_float(value, owner)
    if resolved <= 0.0:
        raise ValueError(f"{owner} must be strictly positive.")
    return resolved


def _positive_int(value: int, owner: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{owner} must be an integer, not a boolean.")
    resolved = index(value)
    if resolved < minimum:
        raise ValueError(f"{owner} must be at least {minimum}.")
    return resolved


def _validate_host_or_traced(array: Array, invalid: Array, message: str, /) -> Array:
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(array, invalid, message)
    if bool(np.asarray(invalid)):
        raise ValueError(message)
    return array


def _real_inexact(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    return array.astype(inexact_result_type(array))


def _require_finite(array: Array, owner: str, /) -> Array:
    return _validate_host_or_traced(
        array,
        ~jnp.all(jnp.isfinite(array)),
        f"{owner} must be finite.",
    )


def _coerce_asset_vector(
    value: ArrayLike,
    num_assets: int,
    owner: str,
    /,
) -> Array:
    array = _require_finite(_real_inexact(value, owner), owner)
    if array.ndim == 0 and num_assets == 1:
        return array.reshape((1,))
    if array.shape != (num_assets,):
        raise ValueError(f"{owner} must have shape ({num_assets},); got {array.shape}.")
    return array


def _coerce_square_matrix(
    value: ArrayLike,
    dimension: int,
    owner: str,
    /,
) -> Array:
    array = _require_finite(_real_inexact(value, owner), owner)
    if array.ndim == 0 and dimension == 1:
        return array.reshape((1, 1))
    if array.shape != (dimension, dimension):
        raise ValueError(
            f"{owner} must have shape ({dimension}, {dimension}); got {array.shape}."
        )
    return array


def _validate_symmetric_psd(
    matrix: Array,
    owner: str,
    tolerance: float,
    /,
    *,
    strict_pd: bool = False,
) -> Array:
    tol = jnp.asarray(tolerance, dtype=matrix.dtype)
    symmetry = jnp.max(jnp.abs(matrix - matrix.T))
    checked_matrix = _validate_host_or_traced(
        matrix,
        symmetry > tol,
        f"{owner} must be symmetric within tolerance {tolerance}.",
    )
    symmetric = jnp.asarray(0.5, dtype=matrix.dtype) * (checked_matrix + checked_matrix.T)
    minimum = HermitianSpectrum(symmetric).minimum_eigenvalue
    if strict_pd:
        return _validate_host_or_traced(
            symmetric,
            minimum <= tol,
            f"{owner} must be strictly positive definite.",
        )
    return _validate_host_or_traced(
        symmetric,
        minimum < -tol,
        f"{owner} must be positive semidefinite.",
    )


@final
class MultiAssetTransientPropagator(StrictModule):
    r"""Matrix-valued sum-of-exponentials transient cross-impact propagator.

    Models discrete-time multi-asset impact with transient kernel
    :math:`G(\tau) = \sum_{k=1}^K G_k e^{-\rho_k \tau}`, symmetric PSD
    temporary impact :math:`\eta`, and symmetric PSD permanent impact
    :math:`\Gamma`. Amplitude matrices :math:`G_k` are permitted to be general
    real matrices so that :func:`diagnose_multi_asset_manipulation` can audit
    both cross-impact symmetry and grid positive semidefiniteness fail-closed.
    """

    amplitudes: Array
    decay_rates: Array
    temporary_impact: Array
    permanent_impact: Array
    num_components: int = eqx.field(static=True)
    num_assets: int = eqx.field(static=True)
    asset_ids: tuple[str, ...] = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        amplitudes: ArrayLike,
        decay_rates: ArrayLike,
        /,
        *,
        temporary_impact: ArrayLike | None = None,
        permanent_impact: ArrayLike | None = None,
        asset_ids: Sequence[str] | None = None,
        model_id: str,
        psd_tolerance: float = 1.0e-10,
    ) -> None:
        tolerance = _nonnegative_float(psd_tolerance, "psd_tolerance")
        amplitudes_arr = _require_finite(
            _real_inexact(amplitudes, "amplitudes"), "amplitudes"
        )
        if (
            amplitudes_arr.ndim != 3
            or amplitudes_arr.shape[0] < 1
            or amplitudes_arr.shape[1] < 1
            or amplitudes_arr.shape[1] != amplitudes_arr.shape[2]
        ):
            raise ValueError(
                "amplitudes must have shape (num_components, num_assets, num_assets) "
                f"with positive dimensions; got {amplitudes_arr.shape}."
            )
        num_components = amplitudes_arr.shape[0]
        num_assets = amplitudes_arr.shape[1]
        rates_arr = _require_finite(
            _real_inexact(decay_rates, "decay_rates"), "decay_rates"
        )
        if rates_arr.shape != (num_components,):
            raise ValueError(
                f"decay_rates must have shape ({num_components},); got {rates_arr.shape}."
            )
        rates_arr = _validate_host_or_traced(
            rates_arr,
            jnp.any(rates_arr <= jnp.asarray(0.0, dtype=rates_arr.dtype)),
            "decay_rates must be strictly positive.",
        )

        dtype_inputs: list[ArrayLike] = [amplitudes_arr, rates_arr]
        if temporary_impact is not None:
            dtype_inputs.append(_real_inexact(temporary_impact, "temporary_impact"))
        if permanent_impact is not None:
            dtype_inputs.append(_real_inexact(permanent_impact, "permanent_impact"))
        dtype = inexact_result_type(*dtype_inputs)

        amplitudes_cast = amplitudes_arr.astype(dtype)
        rates_cast = rates_arr.astype(dtype)
        if temporary_impact is None:
            temp_matrix = jnp.zeros((num_assets, num_assets), dtype=dtype)
        else:
            temp_matrix = _validate_symmetric_psd(
                _coerce_square_matrix(
                    temporary_impact, num_assets, "temporary_impact"
                ).astype(dtype),
                "temporary_impact",
                tolerance,
            )
        if permanent_impact is None:
            perm_matrix = jnp.zeros((num_assets, num_assets), dtype=dtype)
        else:
            perm_matrix = _validate_symmetric_psd(
                _coerce_square_matrix(
                    permanent_impact, num_assets, "permanent_impact"
                ).astype(dtype),
                "permanent_impact",
                tolerance,
            )

        self.amplitudes = amplitudes_cast
        self.decay_rates = rates_cast
        self.temporary_impact = temp_matrix
        self.permanent_impact = perm_matrix
        self.num_components = num_components
        self.num_assets = num_assets
        self.asset_ids = _asset_identifiers(asset_ids, num_assets)
        self.model_id = _identifier(model_id, "model_id")

    def kernel(self, lag: ArrayLike, /) -> Array:
        """Evaluate :math:`G(\\tau) = \\sum_k G_k e^{-\\rho_k \\tau}` for lag >= 0."""

        lag_array = _real_inexact(lag, "lag")
        dtype = inexact_result_type(lag_array, self.amplitudes, self.decay_rates)
        lag_cast = lag_array.astype(dtype)
        lag_cast = eqx.error_if(
            lag_cast,
            jnp.any(lag_cast < jnp.asarray(0.0, dtype=dtype)),
            "Transient kernel lags must be nonnegative.",
        )
        exponentials = jnp.exp(-lag_cast[..., None] * self.decay_rates.astype(dtype))
        return ein.contract(
            "...k,kij->...ij", exponentials, self.amplitudes.astype(dtype)
        )

    @classmethod
    @checked
    def from_transient_propagator(
        cls,
        model: TransientPropagatorModel,
        /,
        *,
        temporary_impact: float = 0.0,
        permanent_impact: float = 0.0,
        asset_id: str = "asset_0",
    ) -> MultiAssetTransientPropagator:
        """Lift a scalar ``TransientPropagatorModel`` to a 1-asset propagator."""

        temp = _nonnegative_float(temporary_impact, "temporary_impact")
        perm = _nonnegative_float(permanent_impact, "permanent_impact")
        dtype = inexact_result_type(model.weights, model.decay_rates)
        return cls(
            model.weights.astype(dtype)[:, None, None],
            model.decay_rates.astype(dtype),
            temporary_impact=jnp.asarray([[temp]], dtype=dtype),
            permanent_impact=jnp.asarray([[perm]], dtype=dtype),
            asset_ids=(_identifier(asset_id, "asset_id"),),
            model_id=model.model_id,
        )

    @classmethod
    @checked
    def from_obizhaeva_wang(
        cls,
        model: ObizhaevaWangModel,
        /,
        *,
        temporary_impact: float = 0.0,
        permanent_impact: float = 0.0,
        asset_id: str = "asset_0",
    ) -> MultiAssetTransientPropagator:
        """Lift an ``ObizhaevaWangModel`` to an exact 1-component propagator."""

        temp = _nonnegative_float(temporary_impact, "temporary_impact")
        perm = _nonnegative_float(permanent_impact, "permanent_impact")
        return cls(
            jnp.asarray([[[1.0 / model.depth]]], dtype=jnp.float64),
            jnp.asarray([model.resilience], dtype=jnp.float64),
            temporary_impact=jnp.asarray([[temp]], dtype=jnp.float64),
            permanent_impact=jnp.asarray([[perm]], dtype=jnp.float64),
            asset_ids=(_identifier(asset_id, "asset_id"),),
            model_id=model.model_id,
        )


@final
class MultiAssetTransientImpactPath(StrictModule):
    """Causal multi-asset transient/permanent state trajectory and cost breakdown."""

    trade_schedule: Array
    dt: Array
    component_states: Array
    pre_trade_impact: Array
    post_trade_impact: Array
    permanent_impact_path: Array
    transient_cost: Array
    temporary_cost: Array
    permanent_cost: Array
    total_impact_cost: Array
    model_id: str = eqx.field(static=True)


def _resolve_step_durations(
    dt: ArrayLike | TimeGrid,
    num_steps: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    if isinstance(dt, TimeGrid):
        if dt.num_steps != num_steps:
            raise ValueError(f"TimeGrid has {dt.num_steps} steps; expected {num_steps}.")
        return dt.durations.astype(dtype)
    dt_array = _real_inexact(dt, "dt").astype(dtype)
    if dt_array.ndim == 0:
        dt_vec = jnp.broadcast_to(dt_array, (num_steps,))
    elif dt_array.shape == (num_steps,):
        dt_vec = dt_array
    else:
        raise ValueError(
            f"dt must be a scalar, a TimeGrid, or have shape ({num_steps},); "
            f"got {dt_array.shape}."
        )
    return eqx.error_if(
        dt_vec,
        jnp.any(~jnp.isfinite(dt_vec) | (dt_vec <= jnp.asarray(0.0, dtype=dtype))),
        "Step durations dt must be finite and strictly positive.",
    )


@checked
def propagate_multi_asset_impact(
    model: MultiAssetTransientPropagator,
    trade_schedule: ArrayLike,
    dt: ArrayLike | TimeGrid,
    /,
    *,
    initial_impact_states: ArrayLike | None = None,
) -> MultiAssetTransientImpactPath:
    """Propagate multi-asset transient and permanent impact states via ``lax.scan``."""

    trades = _real_inexact(trade_schedule, "trade_schedule")
    if trades.ndim == 1 and model.num_assets == 1:
        trades = trades[:, None]
    if trades.ndim != 2 or trades.shape[0] < 1 or trades.shape[1] != model.num_assets:
        raise ValueError(
            "trade_schedule must have shape (num_steps, num_assets) with at least "
            f"one step and {model.num_assets} assets; got {trades.shape}."
        )
    num_steps = trades.shape[0]
    dt_dtype_source = (
        dt.durations if isinstance(dt, TimeGrid) else _real_inexact(dt, "dt")
    )
    dtype_inputs: list[ArrayLike] = [
        model.amplitudes,
        model.decay_rates,
        model.temporary_impact,
        model.permanent_impact,
        trades,
        dt_dtype_source,
    ]
    if initial_impact_states is not None:
        dtype_inputs.append(_real_inexact(initial_impact_states, "initial_impact_states"))
    dtype = inexact_result_type(*dtype_inputs)
    trades_cast = eqx.error_if(
        trades.astype(dtype),
        ~jnp.all(jnp.isfinite(trades)),
        "trade_schedule must be finite.",
    )
    durations = _resolve_step_durations(dt, num_steps, dtype)
    expected_init = (model.num_components, model.num_assets)
    if initial_impact_states is None:
        init_components = jnp.zeros(expected_init, dtype=dtype)
    else:
        init_raw = _real_inexact(initial_impact_states, "initial_impact_states").astype(
            dtype
        )
        if init_raw.shape != expected_init:
            raise ValueError(
                f"initial_impact_states must have shape {expected_init}; "
                f"got {init_raw.shape}."
            )
        init_components = eqx.error_if(
            init_raw,
            ~jnp.all(jnp.isfinite(init_raw)),
            "initial_impact_states must be finite.",
        )

    amplitudes = model.amplitudes.astype(dtype)
    decay_rates = model.decay_rates.astype(dtype)
    temp_impact = model.temporary_impact.astype(dtype)
    perm_impact = model.permanent_impact.astype(dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    init_perm = jnp.zeros((model.num_assets,), dtype=dtype)

    def _step(
        carry: tuple[Array, Array],
        step_data: tuple[Array, Array],
    ) -> tuple[
        tuple[Array, Array],
        tuple[Array, Array, Array, Array, Array, Array, Array],
    ]:
        component_state, permanent_state = carry
        trade, duration = step_data
        pre_impact = jnp.sum(component_state, axis=0)
        jump = ein.contract("kij,j->ki", amplitudes, trade)
        post_component = component_state + jump
        post_impact = jnp.sum(post_component, axis=0)
        step_transient = jnp.dot(trade, half * (pre_impact + post_impact))
        step_temporary = jnp.dot(trade, temp_impact @ trade)
        perm_jump = perm_impact @ trade
        step_permanent = jnp.dot(trade, permanent_state + half * perm_jump)
        decay = jnp.exp(-decay_rates * duration)[:, None]
        next_component = decay * post_component
        next_permanent = permanent_state + perm_jump
        outputs = (
            next_component,
            pre_impact,
            post_impact,
            next_permanent,
            step_transient,
            step_temporary,
            step_permanent,
        )
        return (next_component, next_permanent), outputs

    _, scanned = jax.lax.scan(
        _step,
        (init_components, init_perm),
        (trades_cast, durations),
    )
    (
        evolved_components,
        pre_impact,
        post_impact,
        evolved_perm,
        transient_terms,
        temporary_terms,
        permanent_terms,
    ) = scanned
    component_states = jnp.concatenate(
        (init_components[None, :, :], evolved_components), axis=0
    )
    permanent_path = jnp.concatenate((init_perm[None, :], evolved_perm), axis=0)
    transient_cost = jnp.sum(transient_terms)
    temporary_cost = jnp.sum(temporary_terms)
    permanent_cost = jnp.sum(permanent_terms)
    return MultiAssetTransientImpactPath(
        trade_schedule=trades_cast,
        dt=durations,
        component_states=component_states,
        pre_trade_impact=pre_impact,
        post_trade_impact=post_impact,
        permanent_impact_path=permanent_path,
        transient_cost=transient_cost,
        temporary_cost=temporary_cost,
        permanent_cost=permanent_cost,
        total_impact_cost=transient_cost + temporary_cost + permanent_cost,
        model_id=model.model_id,
    )


@final
class MultiAssetManipulationEvidence(StrictModule):
    """Finite-grid cross-impact symmetry and positive-semidefiniteness evidence."""

    minimum_eigenvalue: Array
    symmetry_residual: Array
    threshold: Array
    finite: Array
    manipulation_free: Array
    status: Array
    model_id: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)


def _build_causal_cost_hessian(
    model: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    dtype: jnp.dtype,
    /,
    *,
    include_temporary: bool = True,
) -> tuple[Array, Array]:
    """Assemble exact symmetric causal quadratic-cost Hessian and kernel asymmetry."""

    num_steps = time_grid.num_steps
    num_assets = model.num_assets
    times = time_grid.times[:-1].astype(dtype)
    lags = jnp.abs(times[:, None] - times[None, :])
    kernel_blocks = model.kernel(lags).astype(dtype)
    kernel_transpose = jnp.swapaxes(kernel_blocks, -1, -2)
    symmetry_residual = jnp.max(jnp.abs(kernel_blocks - kernel_transpose))

    step_index = jnp.arange(num_steps, dtype=jnp.int32)
    lower = step_index[:, None] > step_index[None, :]
    upper = step_index[:, None] < step_index[None, :]
    half = jnp.asarray(0.5, dtype=dtype)
    diagonal_block = half * (kernel_blocks + kernel_transpose)
    hessian_blocks = jnp.where(
        lower[:, :, None, None],
        kernel_blocks,
        jnp.where(upper[:, :, None, None], kernel_transpose, diagonal_block),
    )
    if include_temporary:
        two = jnp.asarray(2.0, dtype=dtype)
        diag_eye = jnp.eye(num_steps, dtype=dtype)[:, :, None, None]
        hessian_blocks = (
            hessian_blocks
            + diag_eye * (two * model.temporary_impact.astype(dtype))[None, None, :, :]
        )
    hessian = jnp.transpose(hessian_blocks, (0, 2, 1, 3)).reshape(
        (num_steps * num_assets, num_steps * num_assets)
    )
    hessian = half * (hessian + hessian.T)
    return hessian, symmetry_residual


@checked
def diagnose_multi_asset_manipulation(
    model: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> MultiAssetManipulationEvidence:
    """Certify absence of discrete-grid cross-impact price manipulation."""

    threshold_value = _nonnegative_float(tolerance, "tolerance")
    dtype = inexact_result_type(
        model.amplitudes,
        model.decay_rates,
        model.temporary_impact,
        time_grid.times,
    )
    hessian, symmetry_residual = _build_causal_cost_hessian(
        model, time_grid, dtype, include_temporary=True
    )
    finite = jnp.all(jnp.isfinite(hessian)) & jnp.isfinite(symmetry_residual)
    safe_hessian = jnp.where(finite, hessian, jnp.zeros_like(hessian))
    minimum = jnp.where(
        finite,
        HermitianSpectrum(safe_hessian).minimum_eigenvalue.astype(dtype),
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    threshold = jnp.asarray(threshold_value, dtype=dtype)
    symmetric_kernel = symmetry_residual <= threshold
    psd_kernel = minimum >= -threshold
    manipulation_free = finite & symmetric_kernel & psd_kernel
    status = jnp.where(
        ~finite,
        jnp.asarray(int(ManipulationCertificateStatus.NONFINITE_KERNEL), dtype=jnp.int32),
        jnp.where(
            ~symmetric_kernel,
            jnp.asarray(
                int(ManipulationCertificateStatus.ASYMMETRIC_KERNEL), dtype=jnp.int32
            ),
            jnp.where(
                ~psd_kernel,
                jnp.asarray(
                    int(ManipulationCertificateStatus.INDEFINITE_KERNEL),
                    dtype=jnp.int32,
                ),
                jnp.asarray(
                    int(ManipulationCertificateStatus.MANIPULATION_FREE),
                    dtype=jnp.int32,
                ),
            ),
        ),
    )
    return MultiAssetManipulationEvidence(
        minimum_eigenvalue=minimum,
        symmetry_residual=symmetry_residual,
        threshold=threshold,
        finite=finite,
        manipulation_free=manipulation_free,
        status=status,
        model_id=model.model_id,
        scope=_MANIPULATION_SCOPE,
    )


@final
class TransientExecutionPlan(StrictModule):
    """Solver, risk-aversion, power-law temporary impact, and audit configuration."""

    risk_aversion: float = eqx.field(static=True)
    power_exponent: float | None = eqx.field(static=True)
    terminal_mode: TerminalInventoryMode = eqx.field(static=True)
    terminal_penalty_weight: float = eqx.field(static=True)
    solver_backend: ExecutionSolverBackend = eqx.field(static=True)
    require_manipulation_free: bool = eqx.field(static=True)
    manipulation_tolerance: float = eqx.field(static=True)
    solver_tolerance: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    max_kkt_dimension: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        risk_aversion: float = 0.0,
        power_exponent: float | None = None,
        terminal_mode: TerminalInventoryMode = "hard",
        terminal_penalty_weight: float = 0.0,
        solver_backend: ExecutionSolverBackend = "auto",
        require_manipulation_free: bool = True,
        manipulation_tolerance: float = 1.0e-10,
        solver_tolerance: float = 1.0e-9,
        maximum_iterations: int = 200,
        max_kkt_dimension: int = 1024,
        plan_id: str = "transient-execution-plan",
    ) -> None:
        resolved_risk = _nonnegative_float(risk_aversion, "risk_aversion")
        if power_exponent is None:
            resolved_exponent = None
        else:
            resolved_exponent = _finite_float(power_exponent, "power_exponent")
            if resolved_exponent <= 1.0:
                raise ValueError(
                    "power_exponent must be strictly greater than 1.0 for convex "
                    "power-law temporary impact."
                )
        resolved_terminal_mode = parse(
            terminal_mode, TerminalInventoryMode, "terminal_mode"
        )
        resolved_terminal_penalty = _nonnegative_float(
            terminal_penalty_weight, "terminal_penalty_weight"
        )
        resolved_backend = parse(solver_backend, ExecutionSolverBackend, "solver_backend")
        if not isinstance(require_manipulation_free, bool):
            raise TypeError("require_manipulation_free must be a boolean.")
        resolved_manip_tol = _nonnegative_float(
            manipulation_tolerance, "manipulation_tolerance"
        )
        resolved_solver_tol = _positive_float(solver_tolerance, "solver_tolerance")
        resolved_max_iter = _positive_int(maximum_iterations, "maximum_iterations")
        resolved_max_kkt = _positive_int(max_kkt_dimension, "max_kkt_dimension")
        resolved_plan_id = _identifier(plan_id, "plan_id")

        self.risk_aversion = resolved_risk
        self.power_exponent = resolved_exponent
        self.terminal_mode = resolved_terminal_mode
        self.terminal_penalty_weight = resolved_terminal_penalty
        self.solver_backend = resolved_backend
        self.require_manipulation_free = require_manipulation_free
        self.manipulation_tolerance = resolved_manip_tol
        self.solver_tolerance = resolved_solver_tol
        self.maximum_iterations = resolved_max_iter
        self.max_kkt_dimension = resolved_max_kkt
        self.plan_id = resolved_plan_id


@final
class TransientExecutionResult(StrictModule):
    """Optimal multi-asset execution schedule, state trajectory, and solver evidence."""

    trade_schedule: Array
    inventory_trajectory: Array
    transient_impact_states: Array
    total_expected_cost: Array
    impact_cost: Array
    transient_impact_cost: Array
    temporary_impact_cost: Array
    permanent_impact_cost: Array
    risk_cost: Array
    drift_gain: Array
    manipulation_evidence: MultiAssetManipulationEvidence
    solver_result: ConvexProgramResult | None
    solver_status: Array
    converged: Array
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)
    model_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    solver_backend: str = eqx.field(static=True)
    physical_law_id: str | None = eqx.field(static=True)
    scope: str = eqx.field(static=True)


def _resolve_propagator(
    model: TransientExecutionModel, /
) -> tuple[MultiAssetTransientPropagator, float | None]:
    if isinstance(model, MultiAssetTransientPropagator):
        return model, None
    if isinstance(model, TransientPropagatorModel):
        return MultiAssetTransientPropagator.from_transient_propagator(model), None
    return (
        MultiAssetTransientPropagator.from_obizhaeva_wang(model),
        model.maximum_trade_quantity,
    )


def _coerce_trade_bound(
    value: ArrayLike | None,
    num_steps: int,
    num_assets: int,
    default: float,
    dtype: jnp.dtype,
    owner: str,
    /,
) -> Array:
    if value is None:
        return jnp.full((num_steps, num_assets), default, dtype=dtype)
    array = _real_inexact(value, owner).astype(dtype)
    if array.ndim == 0:
        return jnp.broadcast_to(array, (num_steps, num_assets))
    if array.shape == (num_assets,):
        return jnp.broadcast_to(array[None, :], (num_steps, num_assets))
    if array.shape == (num_steps,) and num_assets == 1:
        return array[:, None]
    if array.shape == (num_steps, num_assets):
        return array
    raise ValueError(
        f"{owner} must be scalar, shape ({num_assets},), or shape "
        f"({num_steps}, {num_assets}); got {array.shape}."
    )


def _coerce_inventory_bound(
    value: ArrayLike | None,
    initial_inventory: Array,
    num_steps: int,
    num_assets: int,
    default: float,
    dtype: jnp.dtype,
    owner: str,
    *,
    is_lower: bool,
) -> Array:
    if value is None:
        return jnp.full((num_steps, num_assets), default, dtype=dtype)
    array = _real_inexact(value, owner).astype(dtype)
    if array.ndim == 0:
        return jnp.broadcast_to(array, (num_steps, num_assets))
    if array.shape == (num_assets,):
        return jnp.broadcast_to(array[None, :], (num_steps, num_assets))
    if array.shape == (num_steps,) and num_assets == 1:
        return array[:, None]
    if array.shape == (num_steps, num_assets):
        return array
    if array.shape == (num_steps + 1,) and num_assets == 1:
        array = array[:, None]
    if array.shape == (num_steps + 1, num_assets):
        init_bound = array[0]
        violated = (
            jnp.any(initial_inventory < init_bound)
            if is_lower
            else jnp.any(initial_inventory > init_bound)
        )
        _validate_host_or_traced(
            init_bound,
            violated,
            f"initial_inventory violates {owner}[0].",
        )
        return array[1:]
    raise ValueError(
        f"{owner} must be scalar, shape ({num_assets},), ({num_steps}, {num_assets}), "
        f"or ({num_steps + 1}, {num_assets}); got {array.shape}."
    )


def _coerce_time_asset_path(
    value: ArrayLike | None,
    num_rows: int,
    num_assets: int,
    dtype: jnp.dtype,
    owner: str,
    /,
) -> Array:
    if value is None:
        return jnp.zeros((num_rows, num_assets), dtype=dtype)
    array = _require_finite(_real_inexact(value, owner), owner).astype(dtype)
    if array.ndim == 1 and num_assets == 1 and array.shape == (num_rows,):
        return array[:, None]
    if array.shape != (num_rows, num_assets):
        raise ValueError(
            f"{owner} must have shape ({num_rows}, {num_assets}); got {array.shape}."
        )
    return array


def _inventory_accumulation_matrix(
    num_steps: int, num_assets: int, dtype: jnp.dtype, /
) -> Array:
    lower = jnp.tril(jnp.ones((num_steps, num_steps), dtype=dtype))
    eye = jnp.eye(num_assets, dtype=dtype)
    return jnp.kron(lower, eye)


def _initial_impact_linear_term(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    initial_impact_states: Array | None,
    dtype: jnp.dtype,
    /,
) -> Array:
    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    if initial_impact_states is None:
        return jnp.zeros((num_steps * num_assets,), dtype=dtype)
    elapsed = (time_grid.times[:-1] - time_grid.times[0]).astype(dtype)
    decays = jnp.exp(-elapsed[:, None] * propagator.decay_rates.astype(dtype)[None, :])
    projected = ein.contract("tk,ki->ti", decays, initial_impact_states.astype(dtype))
    return projected.reshape((num_steps * num_assets,))


def _assemble_execution_objective(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    initial_inventory: Array,
    terminal_inventory: Array,
    target_inventory_path: Array,
    expected_drift: Array,
    covariance: Array,
    initial_impact_states: Array | None,
    plan: TransientExecutionPlan,
    include_quadratic_temp: bool,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    """Assemble symmetric PSD Hessian, linear vector, and inventory operator S."""

    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    num_vars = num_steps * num_assets
    hessian, _ = _build_causal_cost_hessian(
        propagator, time_grid, dtype, include_temporary=include_quadratic_temp
    )
    ones_block = jnp.ones((num_steps, num_steps), dtype=dtype)
    hessian = hessian + jnp.kron(ones_block, propagator.permanent_impact.astype(dtype))
    linear = _initial_impact_linear_term(
        propagator, time_grid, initial_impact_states, dtype
    )

    accum = _inventory_accumulation_matrix(num_steps, num_assets, dtype)
    durations = time_grid.durations.astype(dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    if plan.risk_aversion > 0.0:
        risk_scale = two * jnp.asarray(plan.risk_aversion, dtype=dtype)
        stage_weights = jnp.diag(durations * risk_scale)
        weight_matrix = jnp.kron(stage_weights, covariance)
        q0_stack = jnp.broadcast_to(
            initial_inventory[None, :], (num_steps, num_assets)
        ).reshape((num_vars,))
        target_stack = target_inventory_path[1:].reshape((num_vars,))
        offset = q0_stack - target_stack
        hessian = hessian + accum.T @ weight_matrix @ accum
        linear = linear + accum.T @ (weight_matrix @ offset)

    if plan.terminal_mode == "soft" and plan.terminal_penalty_weight > 0.0:
        sum_op = jnp.kron(
            jnp.ones((1, num_steps), dtype=dtype), jnp.eye(num_assets, dtype=dtype)
        )
        term_weight = two * jnp.asarray(plan.terminal_penalty_weight, dtype=dtype)
        term_matrix = term_weight * covariance
        hessian = hessian + sum_op.T @ term_matrix @ sum_op
        linear = linear + sum_op.T @ (
            term_matrix @ (initial_inventory - terminal_inventory)
        )

    drift_weights = (durations[:, None] * expected_drift).reshape((num_vars,))
    linear = linear - accum.T @ drift_weights
    half = jnp.asarray(0.5, dtype=dtype)
    hessian = half * (hessian + hessian.T)
    return hessian, linear, accum


def _assemble_inventory_inequalities(
    accum: Array,
    initial_inventory: Array,
    terminal_inventory: Array,
    inv_lower: Array,
    inv_upper: Array,
    hard_terminal: bool,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    num_vars = accum.shape[1]
    num_steps = inv_lower.shape[0]
    num_assets = inv_lower.shape[1]
    if hard_terminal:
        violated = jnp.any(
            (terminal_inventory < inv_lower[-1]) | (terminal_inventory > inv_upper[-1])
        )
        _validate_host_or_traced(
            terminal_inventory,
            violated,
            "terminal_inventory violates inventory bounds.",
        )
        active_steps = num_steps - 1
    else:
        active_steps = num_steps
    if active_steps == 0:
        return jnp.empty((0, num_vars), dtype=dtype), jnp.empty((0,), dtype=dtype)
    active_count = active_steps * num_assets
    q0_stack = jnp.broadcast_to(
        initial_inventory[None, :], (active_steps, num_assets)
    ).reshape((active_count,))
    flat_lower = inv_lower[:active_steps].reshape((active_count,))
    flat_upper = inv_upper[:active_steps].reshape((active_count,))

    lower_indices = np.flatnonzero(np.isfinite(np.asarray(flat_lower)))
    upper_indices = np.flatnonzero(np.isfinite(np.asarray(flat_upper)))
    rows: list[Array] = []
    rhs_parts: list[Array] = []
    if lower_indices.size > 0:
        idx = jnp.asarray(lower_indices, dtype=jnp.int32)
        rows.append(-accum[idx, :])
        rhs_parts.append(q0_stack[idx] - flat_lower[idx])
    if upper_indices.size > 0:
        idx = jnp.asarray(upper_indices, dtype=jnp.int32)
        rows.append(accum[idx, :])
        rhs_parts.append(flat_upper[idx] - q0_stack[idx])
    if not rows:
        return jnp.empty((0, num_vars), dtype=dtype), jnp.empty((0,), dtype=dtype)
    return jnp.concatenate(rows, axis=0), jnp.concatenate(rhs_parts, axis=0)


def _select_execution_backend(
    plan: TransientExecutionPlan,
    use_power_cone: bool,
    kkt_dimension: int,
    /,
) -> Literal["dense_qp", "clarabel"]:
    match plan.solver_backend:
        case "dense_qp":
            if use_power_cone:
                raise ValueError(
                    "Power-law temporary impact requires conic optimization; "
                    "select solver_backend='clarabel' or 'auto'."
                )
            return "dense_qp"
        case "clarabel":
            return "clarabel"
        case "auto":
            if use_power_cone or kkt_dimension > plan.max_kkt_dimension:
                return "clarabel"
            return "dense_qp"
        case _:
            assert_never(plan.solver_backend)


def _solve_qp_execution(
    hessian: Array,
    linear: Array,
    eq_matrix: Array | None,
    eq_rhs: Array | None,
    ineq_matrix: Array,
    ineq_rhs: Array,
    trade_lower: Array,
    trade_upper: Array,
    plan: TransientExecutionPlan,
    backend: Literal["dense_qp", "clarabel"],
    problem_id: str,
    /,
) -> ConvexProgramResult:
    bounds = Bounds(trade_lower.reshape((-1,)), trade_upper.reshape((-1,)))
    qp = QuadraticProgram(
        hessian,
        linear,
        equality_matrix=eq_matrix,
        equality_rhs=eq_rhs,
        inequality_matrix=ineq_matrix if ineq_matrix.shape[0] > 0 else None,
        inequality_rhs=ineq_rhs if ineq_rhs.shape[0] > 0 else None,
        bounds=bounds,
        problem_id=problem_id,
        convexity_evidence="verified",
    )
    if backend == "dense_qp":
        policy = ConvexSolvePolicy(
            DensePrimalDualQP(max_kkt_dimension=plan.max_kkt_dimension),
            termination=ConvexTermination(
                absolute=plan.solver_tolerance,
                relative=0.0,
                maximum_steps=plan.maximum_iterations,
            ),
            failure=FailurePolicy("status"),
        )
        return solve_quadratic_program(qp, policy=policy)
    conic_rows: list[Array] = []
    conic_rhs: list[Array] = []
    cones: list[AbstractConvexCone] = []
    if eq_matrix is not None and eq_rhs is not None and eq_matrix.shape[0] > 0:
        conic_rows.append(eq_matrix)
        conic_rhs.append(eq_rhs)
        cones.append(ZeroCone(eq_matrix.shape[0]))
    if ineq_matrix.shape[0] > 0:
        conic_rows.append(ineq_matrix)
        conic_rhs.append(ineq_rhs)
        cones.append(NonnegativeCone(ineq_matrix.shape[0]))
    num_vars = hessian.shape[0]
    if conic_rows:
        matrix = jnp.concatenate(conic_rows, axis=0)
        rhs = jnp.concatenate(conic_rhs, axis=0)
        cone: AbstractConvexCone = ProductCone(tuple(cones))
    else:
        matrix = jnp.empty((0, num_vars), dtype=hessian.dtype)
        rhs = jnp.empty((0,), dtype=hessian.dtype)
        cone = ZeroCone(0)
    program = ConicProgram(
        hessian,
        linear,
        matrix,
        rhs,
        cone,
        bounds=bounds,
        problem_id=problem_id,
        convexity_evidence="verified",
    )
    policy = ConvexSolvePolicy(
        ClarabelInteriorPoint(),
        termination=ConvexTermination(
            absolute=plan.solver_tolerance,
            relative=plan.solver_tolerance,
            maximum_steps=plan.maximum_iterations,
        ),
        failure=FailurePolicy("status"),
    )
    return solve_conic_program(program, policy=policy)


def _solve_power_cone_execution(
    hessian_v: Array,
    linear_v: Array,
    eq_matrix_v: Array | None,
    eq_rhs_v: Array | None,
    ineq_matrix_v: Array,
    ineq_rhs_v: Array,
    trade_lower: Array,
    trade_upper: Array,
    temp_diag: Array,
    num_steps: int,
    num_assets: int,
    power_exponent: float,
    plan: TransientExecutionPlan,
    problem_id: str,
    /,
) -> ConvexProgramResult:
    """Lower power-law temporary impact to ConicProgram with PowerCone(1 / p)."""

    dtype = hessian_v.dtype
    num_v = num_steps * num_assets
    active_asset_indices = np.flatnonzero(np.asarray(temp_diag) > 0.0)
    active_pairs = [
        (step, int(asset)) for step in range(num_steps) for asset in active_asset_indices
    ]
    num_epigraph = len(active_pairs)
    total_vars = num_v + num_epigraph

    quadratic = jnp.zeros((total_vars, total_vars), dtype=dtype)
    quadratic = quadratic.at[:num_v, :num_v].set(hessian_v)
    epigraph_weights = jnp.asarray(
        [float(np.asarray(temp_diag[asset])) for _, asset in active_pairs],
        dtype=dtype,
    )
    linear = jnp.concatenate((linear_v, epigraph_weights), axis=0)

    conic_rows: list[Array] = []
    conic_rhs: list[Array] = []
    cones: list[AbstractConvexCone] = []
    if eq_matrix_v is not None and eq_rhs_v is not None and eq_matrix_v.shape[0] > 0:
        pad = jnp.zeros((eq_matrix_v.shape[0], num_epigraph), dtype=dtype)
        conic_rows.append(jnp.concatenate((eq_matrix_v, pad), axis=1))
        conic_rhs.append(eq_rhs_v)
        cones.append(ZeroCone(eq_matrix_v.shape[0]))
    if ineq_matrix_v.shape[0] > 0:
        pad = jnp.zeros((ineq_matrix_v.shape[0], num_epigraph), dtype=dtype)
        conic_rows.append(jnp.concatenate((ineq_matrix_v, pad), axis=1))
        conic_rhs.append(ineq_rhs_v)
        cones.append(NonnegativeCone(ineq_matrix_v.shape[0]))

    power_matrix = np.zeros((3 * num_epigraph, total_vars), dtype=np.dtype(dtype))
    power_rhs = np.zeros((3 * num_epigraph,), dtype=np.dtype(dtype))
    cone_alpha = 1.0 / power_exponent
    for epi_idx, (step, asset) in enumerate(active_pairs):
        row = 3 * epi_idx
        var_v = step * num_assets + asset
        var_s = num_v + epi_idx
        power_matrix[row, var_s] = -1.0
        power_rhs[row + 1] = 1.0
        power_matrix[row + 2, var_v] = -1.0
        cones.append(PowerCone(cone_alpha))
    if num_epigraph > 0:
        conic_rows.append(jnp.asarray(power_matrix, dtype=dtype))
        conic_rhs.append(jnp.asarray(power_rhs, dtype=dtype))

    matrix = jnp.concatenate(conic_rows, axis=0)
    rhs = jnp.concatenate(conic_rhs, axis=0)
    lower = jnp.concatenate(
        (
            trade_lower.reshape((num_v,)),
            jnp.full((num_epigraph,), -jnp.inf, dtype=dtype),
        ),
        axis=0,
    )
    upper = jnp.concatenate(
        (
            trade_upper.reshape((num_v,)),
            jnp.full((num_epigraph,), jnp.inf, dtype=dtype),
        ),
        axis=0,
    )
    program = ConicProgram(
        quadratic,
        linear,
        matrix,
        rhs,
        ProductCone(tuple(cones)),
        bounds=Bounds(lower, upper),
        problem_id=problem_id,
        convexity_evidence="verified",
    )
    policy = ConvexSolvePolicy(
        ClarabelInteriorPoint(),
        termination=ConvexTermination(
            absolute=plan.solver_tolerance,
            relative=plan.solver_tolerance,
            maximum_steps=plan.maximum_iterations,
        ),
        failure=FailurePolicy("status"),
    )
    return solve_conic_program(program, policy=policy)


def _failed_manipulation_result(
    propagator: MultiAssetTransientPropagator,
    num_steps: int,
    manipulation_evidence: MultiAssetManipulationEvidence,
    plan: TransientExecutionPlan,
    backend_name: str,
    physical_law_id: str | None,
    dtype: jnp.dtype,
    /,
) -> TransientExecutionResult:
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    num_assets = propagator.num_assets
    return TransientExecutionResult(
        trade_schedule=jnp.full((num_steps, num_assets), jnp.nan, dtype=dtype),
        inventory_trajectory=jnp.full((num_steps + 1, num_assets), jnp.nan, dtype=dtype),
        transient_impact_states=jnp.full(
            (num_steps + 1, propagator.num_components, num_assets),
            jnp.nan,
            dtype=dtype,
        ),
        total_expected_cost=nan,
        impact_cost=nan,
        transient_impact_cost=nan,
        temporary_impact_cost=nan,
        permanent_impact_cost=nan,
        risk_cost=nan,
        drift_gain=nan,
        manipulation_evidence=manipulation_evidence,
        solver_result=None,
        solver_status=jnp.asarray(
            int(ConvexProgramStatus.INVALID_PROBLEM), dtype=jnp.int32
        ),
        converged=jnp.asarray(False, dtype=jnp.bool_),
        live_trading=False,
        trade_emission=False,
        model_id=propagator.model_id,
        plan_id=plan.plan_id,
        solver_backend=backend_name,
        physical_law_id=physical_law_id,
        scope=_EXECUTION_SCOPE,
    )


def _validate_power_law_temporary(
    propagator: MultiAssetTransientPropagator,
    plan: TransientExecutionPlan,
    /,
) -> tuple[bool, Array]:
    temp = propagator.temporary_impact
    diag = jnp.diag(temp)
    if plan.power_exponent is None or plan.power_exponent == 2.0:
        return False, diag
    off_diag = temp - jnp.diag(diag)
    if bool(np.asarray(jnp.max(jnp.abs(off_diag)) > 1.0e-12)):
        raise ValueError(
            "Power-law temporary impact requires a diagonal temporary_impact matrix."
        )
    has_active_temp = bool(np.asarray(jnp.any(diag > 0.0)))
    return has_active_temp, diag


def _decompose_execution_costs(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    trade_schedule: Array,
    initial_inventory: Array,
    terminal_inventory: Array,
    target_inventory_path: Array,
    expected_drift: Array,
    covariance: Array,
    initial_impact_states: Array | None,
    plan: TransientExecutionPlan,
    use_power_cone: bool,
    temp_diag: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    impact_path = propagate_multi_asset_impact(
        propagator,
        trade_schedule,
        time_grid,
        initial_impact_states=initial_impact_states,
    )
    dtype = trade_schedule.dtype
    cumulative = jnp.cumsum(trade_schedule, axis=0)
    inventory_trajectory = jnp.concatenate(
        (initial_inventory[None, :], initial_inventory[None, :] + cumulative), axis=0
    )
    transient_cost = impact_path.transient_cost
    permanent_cost = impact_path.permanent_cost
    if use_power_cone and plan.power_exponent is not None:
        exponent = jnp.asarray(plan.power_exponent, dtype=dtype)
        temporary_cost = jnp.sum(
            temp_diag.astype(dtype)[None, :] * (jnp.abs(trade_schedule) ** exponent)
        )
    else:
        temporary_cost = impact_path.temporary_cost
    impact_cost = transient_cost + temporary_cost + permanent_cost

    durations = time_grid.durations.astype(dtype)
    inv_error = inventory_trajectory[1:] - target_inventory_path[1:]
    stage_risk = jnp.asarray(plan.risk_aversion, dtype=dtype) * jnp.sum(
        durations * ein.contract("ti,ij,tj->t", inv_error, covariance, inv_error)
    )
    if plan.terminal_mode == "soft" and plan.terminal_penalty_weight > 0.0:
        term_err = inventory_trajectory[-1] - terminal_inventory
        term_risk = jnp.asarray(plan.terminal_penalty_weight, dtype=dtype) * jnp.dot(
            term_err, covariance @ term_err
        )
    else:
        term_risk = jnp.asarray(0.0, dtype=dtype)
    risk_cost = stage_risk + term_risk
    drift_gain = jnp.sum(
        durations * jnp.sum(inventory_trajectory[1:] * expected_drift, axis=-1)
    )
    total_cost = impact_cost + risk_cost - drift_gain
    return (
        inventory_trajectory,
        impact_path.component_states,
        total_cost,
        impact_cost,
        transient_cost,
        temporary_cost,
        permanent_cost,
        risk_cost,
        drift_gain,
    )


def _resolve_terminal_target(
    terminal_inventory: ArrayLike | None,
    target_inventory_path: ArrayLike | None,
    target_path: Array,
    num_assets: int,
    dtype: jnp.dtype,
    /,
) -> Array:
    if terminal_inventory is not None:
        return _coerce_asset_vector(
            terminal_inventory, num_assets, "terminal_inventory"
        ).astype(dtype)
    if target_inventory_path is not None:
        return target_path[-1]
    return jnp.zeros((num_assets,), dtype=dtype)


def _prepare_execution_inputs(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    initial_inventory: ArrayLike,
    terminal_inventory: ArrayLike | None,
    target_inventory_path: ArrayLike | None,
    expected_drift: ArrayLike | None,
    covariance: ArrayLike | None,
    initial_impact_states: ArrayLike | None,
    plan: TransientExecutionPlan,
    /,
) -> tuple[jnp.dtype, Array, Array, Array, Array, Array, Array | None]:
    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    q0 = _coerce_asset_vector(initial_inventory, num_assets, "initial_inventory")
    dtype_inputs: list[ArrayLike] = [
        propagator.amplitudes,
        propagator.decay_rates,
        propagator.temporary_impact,
        propagator.permanent_impact,
        time_grid.times,
        q0,
    ]
    for optional in (
        terminal_inventory,
        target_inventory_path,
        expected_drift,
        covariance,
        initial_impact_states,
    ):
        if optional is not None:
            dtype_inputs.append(_real_inexact(optional, "execution_input"))
    dtype = inexact_result_type(*dtype_inputs)
    q0_cast = q0.astype(dtype)
    target_path = _coerce_time_asset_path(
        target_inventory_path, num_steps + 1, num_assets, dtype, "target_inventory_path"
    )
    q_term = _resolve_terminal_target(
        terminal_inventory, target_inventory_path, target_path, num_assets, dtype
    )
    drift = _coerce_time_asset_path(
        expected_drift, num_steps, num_assets, dtype, "expected_drift"
    )
    if covariance is None:
        if plan.risk_aversion > 0.0:
            raise ValueError("covariance must be provided when plan.risk_aversion > 0.")
        cov_matrix = jnp.eye(num_assets, dtype=dtype)
    else:
        cov_matrix = _validate_symmetric_psd(
            _coerce_square_matrix(covariance, num_assets, "covariance").astype(dtype),
            "covariance",
            plan.manipulation_tolerance,
        )
    if initial_impact_states is None:
        init_states: Array | None = None
    else:
        raw_init = _require_finite(
            _real_inexact(initial_impact_states, "initial_impact_states"),
            "initial_impact_states",
        ).astype(dtype)
        expected_shape = (propagator.num_components, num_assets)
        if raw_init.shape != expected_shape:
            raise ValueError(
                f"initial_impact_states must have shape {expected_shape}; "
                f"got {raw_init.shape}."
            )
        init_states = raw_init
    return dtype, q0_cast, q_term, target_path, drift, cov_matrix, init_states


def _prepare_execution_bounds(
    initial_inventory: Array,
    num_steps: int,
    num_assets: int,
    ow_max_trade: float | None,
    trade_lower_bounds: ArrayLike | None,
    trade_upper_bounds: ArrayLike | None,
    inventory_lower_bounds: ArrayLike | None,
    inventory_upper_bounds: ArrayLike | None,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array]:
    trade_lower = _coerce_trade_bound(
        trade_lower_bounds, num_steps, num_assets, -np.inf, dtype, "trade_lower_bounds"
    )
    trade_upper = _coerce_trade_bound(
        trade_upper_bounds, num_steps, num_assets, np.inf, dtype, "trade_upper_bounds"
    )
    if ow_max_trade is not None:
        max_bound = jnp.asarray(ow_max_trade, dtype=dtype)
        trade_lower = jnp.maximum(trade_lower, -max_bound)
        trade_upper = jnp.minimum(trade_upper, max_bound)
    if bool(np.asarray(jnp.any(trade_lower > trade_upper))):
        raise ValueError("trade_lower_bounds cannot exceed trade_upper_bounds.")
    inv_lower = _coerce_inventory_bound(
        inventory_lower_bounds,
        initial_inventory,
        num_steps,
        num_assets,
        -np.inf,
        dtype,
        "inventory_lower_bounds",
        is_lower=True,
    )
    inv_upper = _coerce_inventory_bound(
        inventory_upper_bounds,
        initial_inventory,
        num_steps,
        num_assets,
        np.inf,
        dtype,
        "inventory_upper_bounds",
        is_lower=False,
    )
    if bool(np.asarray(jnp.any(inv_lower > inv_upper))):
        raise ValueError("inventory_lower_bounds cannot exceed inventory_upper_bounds.")
    return trade_lower, trade_upper, inv_lower, inv_upper


def _dispatch_execution_solver(
    propagator: MultiAssetTransientPropagator,
    num_steps: int,
    num_assets: int,
    q0: Array,
    q_term: Array,
    hessian: Array,
    linear: Array,
    ineq_matrix: Array,
    ineq_rhs: Array,
    trade_lower: Array,
    trade_upper: Array,
    temp_diag: Array,
    use_power_cone: bool,
    manipulation_evidence: MultiAssetManipulationEvidence,
    active_plan: TransientExecutionPlan,
    law_id: str | None,
    dtype: jnp.dtype,
    /,
) -> tuple[str, ConvexProgramResult | None, TransientExecutionResult | None]:
    """Select backend, enforce manipulation refusal, and dispatch QP or conic solver."""
    if active_plan.terminal_mode == "hard":
        eq_matrix: Array | None = jnp.kron(
            jnp.ones((1, num_steps), dtype=dtype), jnp.eye(num_assets, dtype=dtype)
        )
        eq_rhs: Array | None = q_term - q0
        num_eq = num_assets
    else:
        eq_matrix = None
        eq_rhs = None
        num_eq = 0

    num_finite_bounds = int(
        np.sum(np.isfinite(np.asarray(trade_lower)))
        + np.sum(np.isfinite(np.asarray(trade_upper)))
    )
    kkt_dim = (
        num_steps * num_assets + num_eq + 2 * (ineq_matrix.shape[0] + num_finite_bounds)
    )
    backend = _select_execution_backend(active_plan, use_power_cone, kkt_dim)
    if active_plan.require_manipulation_free and not bool(
        np.asarray(manipulation_evidence.manipulation_free)
    ):
        failed = _failed_manipulation_result(
            propagator,
            num_steps,
            manipulation_evidence,
            active_plan,
            backend,
            law_id,
            dtype,
        )
        return backend, None, failed

    problem_id = f"transient-execution:{propagator.model_id}:{active_plan.plan_id}"
    if use_power_cone and active_plan.power_exponent is not None:
        solver_result = _solve_power_cone_execution(
            hessian,
            linear,
            eq_matrix,
            eq_rhs,
            ineq_matrix,
            ineq_rhs,
            trade_lower,
            trade_upper,
            temp_diag,
            num_steps,
            num_assets,
            active_plan.power_exponent,
            active_plan,
            problem_id,
        )
    else:
        solver_result = _solve_qp_execution(
            hessian,
            linear,
            eq_matrix,
            eq_rhs,
            ineq_matrix,
            ineq_rhs,
            trade_lower,
            trade_upper,
            active_plan,
            backend,
            problem_id,
        )
    return backend, solver_result, None


def _finalize_execution_result(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    solver_result: ConvexProgramResult,
    q0: Array,
    q_term: Array,
    target_path: Array,
    drift: Array,
    cov_matrix: Array,
    init_states: Array | None,
    manipulation_evidence: MultiAssetManipulationEvidence,
    active_plan: TransientExecutionPlan,
    use_power_cone: bool,
    temp_diag: Array,
    backend: str,
    law_id: str | None,
    dtype: jnp.dtype,
    /,
) -> TransientExecutionResult:
    """Gate cost decomposition on primal finiteness so failed solves return NaN cleanly."""
    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    num_v = num_steps * num_assets
    trade_schedule = solver_result.primal[:num_v].reshape((num_steps, num_assets))
    primal_finite = jnp.all(jnp.isfinite(trade_schedule))
    converged = solver_result.successful & primal_finite
    safe_trades = jnp.where(primal_finite, trade_schedule, jnp.zeros_like(trade_schedule))
    (
        raw_inventory,
        raw_impact_states,
        raw_total_cost,
        raw_impact_cost,
        raw_transient_cost,
        raw_temporary_cost,
        raw_permanent_cost,
        raw_risk_cost,
        raw_drift_gain,
    ) = _decompose_execution_costs(
        propagator,
        time_grid,
        safe_trades,
        q0,
        q_term,
        target_path,
        drift,
        cov_matrix,
        init_states,
        active_plan,
        use_power_cone,
        temp_diag,
    )
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    inventory_trajectory = jnp.where(
        primal_finite, raw_inventory, jnp.full_like(raw_inventory, jnp.nan)
    )
    impact_states = jnp.where(
        primal_finite, raw_impact_states, jnp.full_like(raw_impact_states, jnp.nan)
    )
    return TransientExecutionResult(
        trade_schedule=trade_schedule,
        inventory_trajectory=inventory_trajectory,
        transient_impact_states=impact_states,
        total_expected_cost=jnp.where(primal_finite, raw_total_cost, nan_scalar),
        impact_cost=jnp.where(primal_finite, raw_impact_cost, nan_scalar),
        transient_impact_cost=jnp.where(primal_finite, raw_transient_cost, nan_scalar),
        temporary_impact_cost=jnp.where(primal_finite, raw_temporary_cost, nan_scalar),
        permanent_impact_cost=jnp.where(primal_finite, raw_permanent_cost, nan_scalar),
        risk_cost=jnp.where(primal_finite, raw_risk_cost, nan_scalar),
        drift_gain=jnp.where(primal_finite, raw_drift_gain, nan_scalar),
        manipulation_evidence=manipulation_evidence,
        solver_result=solver_result,
        solver_status=solver_result.status.astype(jnp.int32),
        converged=converged,
        live_trading=False,
        trade_emission=False,
        model_id=propagator.model_id,
        plan_id=active_plan.plan_id,
        solver_backend=backend,
        physical_law_id=law_id,
        scope=_EXECUTION_SCOPE,
    )


@checked
def solve_transient_execution_control(
    model: TransientExecutionModel,
    time_grid: TimeGrid,
    initial_inventory: ArrayLike,
    /,
    *,
    plan: TransientExecutionPlan | None = None,
    terminal_inventory: ArrayLike | None = None,
    target_inventory_path: ArrayLike | None = None,
    expected_drift: ArrayLike | None = None,
    covariance: ArrayLike | None = None,
    trade_lower_bounds: ArrayLike | None = None,
    trade_upper_bounds: ArrayLike | None = None,
    inventory_lower_bounds: ArrayLike | None = None,
    inventory_upper_bounds: ArrayLike | None = None,
    initial_impact_states: ArrayLike | None = None,
    physical_law: PhysicalLaw | None = None,
) -> TransientExecutionResult:
    """Solve finite-horizon multi-asset transient-impact execution or target tracking."""

    active_plan = TransientExecutionPlan() if plan is None else plan
    propagator, ow_max_trade = _resolve_propagator(model)
    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    dtype, q0, q_term, target_path, drift, cov_matrix, init_states = (
        _prepare_execution_inputs(
            propagator,
            time_grid,
            initial_inventory,
            terminal_inventory,
            target_inventory_path,
            expected_drift,
            covariance,
            initial_impact_states,
            active_plan,
        )
    )
    use_power_cone, temp_diag = _validate_power_law_temporary(propagator, active_plan)
    audit_propagator = (
        MultiAssetTransientPropagator(
            propagator.amplitudes,
            propagator.decay_rates,
            temporary_impact=jnp.zeros_like(propagator.temporary_impact),
            permanent_impact=propagator.permanent_impact,
            asset_ids=propagator.asset_ids,
            model_id=propagator.model_id,
        )
        if use_power_cone
        else propagator
    )
    manipulation_evidence = diagnose_multi_asset_manipulation(
        audit_propagator,
        time_grid,
        tolerance=active_plan.manipulation_tolerance,
    )
    trade_lower, trade_upper, inv_lower, inv_upper = _prepare_execution_bounds(
        q0,
        num_steps,
        num_assets,
        ow_max_trade,
        trade_lower_bounds,
        trade_upper_bounds,
        inventory_lower_bounds,
        inventory_upper_bounds,
        dtype,
    )
    hessian, linear, accum = _assemble_execution_objective(
        propagator,
        time_grid,
        q0,
        q_term,
        target_path,
        drift,
        cov_matrix,
        init_states,
        active_plan,
        not use_power_cone,
        dtype,
    )
    ineq_matrix, ineq_rhs = _assemble_inventory_inequalities(
        accum,
        q0,
        q_term,
        inv_lower,
        inv_upper,
        active_plan.terminal_mode == "hard",
        dtype,
    )
    law_id = None if physical_law is None else physical_law.law_id
    backend, solver_result, failed = _dispatch_execution_solver(
        propagator,
        num_steps,
        num_assets,
        q0,
        q_term,
        hessian,
        linear,
        ineq_matrix,
        ineq_rhs,
        trade_lower,
        trade_upper,
        temp_diag,
        use_power_cone,
        manipulation_evidence,
        active_plan,
        law_id,
        dtype,
    )
    if failed is not None or solver_result is None:
        return (
            failed
            if failed is not None
            else _failed_manipulation_result(
                propagator,
                num_steps,
                manipulation_evidence,
                active_plan,
                backend,
                law_id,
                dtype,
            )
        )
    return _finalize_execution_result(
        propagator,
        time_grid,
        solver_result,
        q0,
        q_term,
        target_path,
        drift,
        cov_matrix,
        init_states,
        manipulation_evidence,
        active_plan,
        use_power_cone,
        temp_diag,
        backend,
        law_id,
        dtype,
    )


def _block_diag(blocks: Sequence[Array], dtype: jnp.dtype, /) -> Array:
    sizes = [block.shape[0] for block in blocks]
    total = sum(sizes)
    result = jnp.zeros((total, total), dtype=dtype)
    cursor = 0
    for block, size in zip(blocks, sizes, strict=True):
        result = result.at[cursor : cursor + size, cursor : cursor + size].set(block)
        cursor += size
    return result


def _validate_propagator_components_psd(
    propagator: MultiAssetTransientPropagator,
    tolerance: float,
    /,
) -> None:
    for component in range(propagator.num_components):
        _validate_symmetric_psd(
            propagator.amplitudes[component],
            f"propagator.amplitudes[{component}]",
            tolerance,
        )


def _build_lqg_dynamics(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    drift_transition: Array,
    drift_bias: Array,
    impact_process_cov: Array,
    drift_process_cov: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Assemble time-varying A, B, bias, G_noise, Omega for state [q; y; mu]."""

    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    num_comp = propagator.num_components
    impact_dim = num_comp * num_assets
    state_dim = (2 + num_comp) * num_assets
    noise_dim = (1 + num_comp) * num_assets
    durations = time_grid.durations.astype(dtype)
    decays = jnp.exp(-durations[:, None] * propagator.decay_rates.astype(dtype)[None, :])
    eye_n = jnp.eye(num_assets, dtype=dtype)

    def _stage_matrices(decay_row: Array) -> tuple[Array, Array]:
        a_blocks = (
            [eye_n] + [decay_row[k] * eye_n for k in range(num_comp)] + [drift_transition]
        )
        a_stage = _block_diag(a_blocks, dtype)
        b_blocks = (
            [eye_n]
            + [decay_row[k] * eye_n for k in range(num_comp)]
            + [jnp.zeros((num_assets, num_assets), dtype=dtype)]
        )
        b_stage = jnp.concatenate(b_blocks, axis=0)
        return a_stage, b_stage

    dynamics_matrices, control_matrices = jax.vmap(_stage_matrices)(decays)
    bias_single = jnp.concatenate(
        (
            jnp.zeros((num_assets + impact_dim,), dtype=dtype),
            drift_bias,
        ),
        axis=0,
    )
    dynamics_bias = jnp.broadcast_to(bias_single[None, :], (num_steps, state_dim))

    noise_factor = jnp.zeros((state_dim, noise_dim), dtype=dtype)
    noise_factor = noise_factor.at[num_assets:, :].set(jnp.eye(noise_dim, dtype=dtype))
    process_noise_factors = jnp.broadcast_to(
        noise_factor[None, :, :], (num_steps, state_dim, noise_dim)
    )
    noise_cov = _block_diag((impact_process_cov, drift_process_cov), dtype)
    process_noise_covariances = jnp.broadcast_to(
        noise_cov[None, :, :], (num_steps, noise_dim, noise_dim)
    )
    return (
        dynamics_matrices,
        control_matrices,
        dynamics_bias,
        process_noise_factors,
        process_noise_covariances,
    )


def _build_lqg_observations(
    propagator: MultiAssetTransientPropagator,
    num_steps: int,
    drift_obs_matrix: Array,
    drift_obs_cov: Array,
    impact_obs_matrix: Array | None,
    impact_obs_cov: Array | None,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    num_assets = propagator.num_assets
    impact_dim = propagator.num_components * num_assets
    state_dim = (2 + propagator.num_components) * num_assets
    p_drift = drift_obs_matrix.shape[0]
    if impact_obs_cov is None:
        obs_single = jnp.zeros((p_drift, state_dim), dtype=dtype)
        obs_single = obs_single.at[:, num_assets + impact_dim :].set(drift_obs_matrix)
        cov_single = drift_obs_cov
    else:
        if impact_obs_matrix is None:
            impact_obs_resolved = jnp.concatenate(
                tuple(
                    propagator.amplitudes[k].astype(dtype)
                    for k in range(propagator.num_components)
                ),
                axis=1,
            )
        else:
            impact_obs_resolved = impact_obs_matrix
        p_impact = impact_obs_resolved.shape[0]
        obs_single = jnp.zeros((p_impact + p_drift, state_dim), dtype=dtype)
        obs_single = obs_single.at[:p_impact, num_assets : num_assets + impact_dim].set(
            impact_obs_resolved
        )
        obs_single = obs_single.at[p_impact:, num_assets + impact_dim :].set(
            drift_obs_matrix
        )
        cov_single = _block_diag((impact_obs_cov, drift_obs_cov), dtype)
    obs_dim = obs_single.shape[0]
    return (
        jnp.broadcast_to(obs_single[None, :, :], (num_steps, obs_dim, state_dim)),
        jnp.broadcast_to(cov_single[None, :, :], (num_steps, obs_dim, obs_dim)),
    )


def _build_lqg_stage_costs(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    covariance: Array,
    drift_completion_scale: Array,
    risk_aversion: float,
    target_inventory_path: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Assemble PSD telescoped transient + exact risk/drift stage costs without inverting Sigma."""

    num_assets = propagator.num_assets
    num_comp = propagator.num_components
    impact_dim = num_comp * num_assets
    state_dim = (2 + num_comp) * num_assets
    mu_start = num_assets + impact_dim
    durations = time_grid.durations.astype(dtype)
    decays = jnp.exp(-durations[:, None] * propagator.decay_rates.astype(dtype)[None, :])
    amplitudes = propagator.amplitudes.astype(dtype)
    temp_impact = propagator.temporary_impact.astype(dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    lam = jnp.asarray(risk_aversion, dtype=dtype)
    eye_n = jnp.eye(num_assets, dtype=dtype)
    inv_2lam = jnp.asarray(0.5 / risk_aversion, dtype=dtype)

    def _stage_cost(
        decay_row: Array, dt_val: Array, target_next: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        q_mat = jnp.zeros((state_dim, state_dim), dtype=dtype)
        n_mat = jnp.zeros((state_dim, num_assets), dtype=dtype)
        r_mat = two * temp_impact
        for k in range(num_comp):
            weight = jnp.asarray(1.0, dtype=dtype) - decay_row[k] * decay_row[k]
            gk = weight * amplitudes[k]
            start = num_assets + k * num_assets
            stop = start + num_assets
            q_mat = q_mat.at[start:stop, start:stop].add(gk)
            n_mat = n_mat.at[start:stop, :].add(gk)
            r_mat = r_mat + gk

        risk_weight = two * lam * dt_val
        weighted_cov = risk_weight * covariance
        neg_dt_eye = -dt_val * eye_n
        mu_block = (inv_2lam * dt_val * drift_completion_scale) * eye_n

        q_mat = q_mat.at[:num_assets, :num_assets].add(weighted_cov)
        q_mat = q_mat.at[:num_assets, mu_start:].add(neg_dt_eye)
        q_mat = q_mat.at[mu_start:, :num_assets].add(neg_dt_eye)
        q_mat = q_mat.at[mu_start:, mu_start:].add(mu_block)

        n_mat = n_mat.at[:num_assets, :].add(weighted_cov)
        n_mat = n_mat.at[mu_start:, :].add(neg_dt_eye)
        r_mat = r_mat + weighted_cov
        q_mat = half * (q_mat + q_mat.T)
        r_mat = half * (r_mat + r_mat.T)

        weighted_target = weighted_cov @ target_next
        q_lin = jnp.zeros((state_dim,), dtype=dtype).at[:num_assets].set(-weighted_target)
        r_lin = -weighted_target
        stage_const = lam * dt_val * jnp.dot(target_next, covariance @ target_next)
        return q_mat, r_mat, n_mat, q_lin, r_lin, stage_const

    return jax.vmap(_stage_cost)(decays, durations, target_inventory_path[1:])


def _build_lqg_terminal_cost(
    propagator: MultiAssetTransientPropagator,
    initial_inventory: Array,
    terminal_inventory: Array,
    terminal_penalty_weight: float,
    terminal_covariance: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    num_assets = propagator.num_assets
    num_comp = propagator.num_components
    state_dim = (2 + num_comp) * num_assets
    two = jnp.asarray(2.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    perm = propagator.permanent_impact.astype(dtype)
    term_weight = jnp.asarray(terminal_penalty_weight, dtype=dtype)

    q_term_block = perm + two * term_weight * terminal_covariance
    y_blocks = [propagator.amplitudes[k].astype(dtype) for k in range(num_comp)]
    zero_mu = jnp.zeros((num_assets, num_assets), dtype=dtype)
    terminal_state_cost = _block_diag([q_term_block, *y_blocks, zero_mu], dtype)
    terminal_state_cost = half * (terminal_state_cost + terminal_state_cost.T)

    term_lin_q = -(perm @ initial_inventory) - (
        two * term_weight * (terminal_covariance @ terminal_inventory)
    )
    terminal_linear = jnp.zeros((state_dim,), dtype=dtype).at[:num_assets].set(term_lin_q)
    terminal_constant = half * jnp.dot(
        initial_inventory, perm @ initial_inventory
    ) + term_weight * jnp.dot(
        terminal_inventory, terminal_covariance @ terminal_inventory
    )
    return terminal_state_cost, terminal_linear, terminal_constant


def _compute_lqg_cost_offsets(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    drift_completion_scale: Array,
    risk_aversion: float,
    drift_transition: Array,
    drift_bias: Array,
    drift_process_cov: Array,
    impact_process_cov: Array,
    initial_impact_mean: Array,
    initial_impact_cov: Array,
    initial_drift_mean: Array,
    initial_drift_cov: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array]:
    """Compute exact exogenous (mean, trace) offsets added during PSD reformulation."""

    num_steps = time_grid.num_steps
    num_comp = propagator.num_components
    half = jnp.asarray(0.5, dtype=dtype)
    g_block = _block_diag(
        [propagator.amplitudes[k].astype(dtype) for k in range(num_comp)], dtype
    )
    trans_mean_offset = half * jnp.dot(initial_impact_mean, g_block @ initial_impact_mean)
    step_count = jnp.asarray(num_steps, dtype=dtype)
    trans_trace_offset = half * jnp.trace(g_block @ initial_impact_cov) + (
        half * step_count * jnp.trace(g_block @ impact_process_cov)
    )

    durations = time_grid.durations.astype(dtype)
    inv_4lam = jnp.asarray(0.25 / risk_aversion, dtype=dtype)

    def _drift_moments(
        carry: tuple[Array, Array],
        dt_val: Array,
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        mean_t, cov_t = carry
        coeff = inv_4lam * dt_val * drift_completion_scale
        mean_term = coeff * jnp.dot(mean_t, mean_t)
        trace_term = coeff * jnp.trace(cov_t)
        next_mean = drift_transition @ mean_t + drift_bias
        next_cov = drift_transition @ cov_t @ drift_transition.T + drift_process_cov
        return (next_mean, next_cov), (mean_term, trace_term)

    _, (drift_mean_terms, drift_trace_terms) = jax.lax.scan(
        _drift_moments,
        (initial_drift_mean, initial_drift_cov),
        durations,
    )
    mean_offset = trans_mean_offset + jnp.sum(drift_mean_terms)
    trace_offset = trans_trace_offset + jnp.sum(drift_trace_terms)
    return mean_offset, trace_offset


def _coerce_observation_matrix(
    value: ArrayLike,
    state_block_dim: int,
    owner: str,
    /,
) -> Array:
    array = _require_finite(_real_inexact(value, owner), owner)
    if array.ndim == 0 and state_block_dim == 1:
        array = array.reshape((1, 1))
    elif array.ndim == 1 and state_block_dim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != state_block_dim:
        raise ValueError(
            f"{owner} must have shape (obs_dim, {state_block_dim}); got {array.shape}."
        )
    return array


def _prepare_impact_observation_channel(
    impact_observation_matrix: ArrayLike | None,
    impact_observation_covariance: ArrayLike | None,
    num_assets: int,
    impact_dim: int,
    dtype: jnp.dtype,
    cov_tol: float,
    /,
) -> tuple[Array | None, Array | None]:
    if impact_observation_covariance is None:
        if impact_observation_matrix is not None:
            raise ValueError(
                "impact_observation_covariance must be supplied when "
                "impact_observation_matrix is provided."
            )
        return None, None
    if impact_observation_matrix is None:
        p_impact = num_assets
        h_y_cast: Array | None = None
    else:
        h_y_cast = _coerce_observation_matrix(
            impact_observation_matrix, impact_dim, "impact_observation_matrix"
        ).astype(dtype)
        p_impact = h_y_cast.shape[0]
    v_y_cast = _validate_symmetric_psd(
        _coerce_square_matrix(
            impact_observation_covariance,
            p_impact,
            "impact_observation_covariance",
        ).astype(dtype),
        "impact_observation_covariance",
        cov_tol,
        strict_pd=True,
    )
    return h_y_cast, v_y_cast


def _prepare_impact_prior(
    initial_impact_mean: ArrayLike | None,
    initial_impact_covariance: ArrayLike | None,
    num_components: int,
    num_assets: int,
    dtype: jnp.dtype,
    cov_tol: float,
    /,
) -> tuple[Array, Array]:
    impact_dim = num_components * num_assets
    if initial_impact_mean is None:
        y0_mean = jnp.zeros((impact_dim,), dtype=dtype)
    else:
        y0_raw = _require_finite(
            _real_inexact(initial_impact_mean, "initial_impact_mean"),
            "initial_impact_mean",
        ).astype(dtype)
        if y0_raw.shape == (num_components, num_assets):
            y0_mean = y0_raw.reshape((impact_dim,))
        elif y0_raw.shape == (impact_dim,):
            y0_mean = y0_raw
        else:
            raise ValueError(
                f"initial_impact_mean must have shape ({impact_dim},) or "
                f"({num_components}, {num_assets}); got {y0_raw.shape}."
            )
    y0_cov = (
        jnp.zeros((impact_dim, impact_dim), dtype=dtype)
        if initial_impact_covariance is None
        else _validate_symmetric_psd(
            _coerce_square_matrix(
                initial_impact_covariance, impact_dim, "initial_impact_covariance"
            ).astype(dtype),
            "initial_impact_covariance",
            cov_tol,
        )
    )
    return y0_mean, y0_cov


class _ValidatedPartialInfoInputs(NamedTuple):
    dtype: jnp.dtype
    q0: Array
    q_term: Array
    target_path: Array
    cov: Array
    drift_completion_scale: Array
    term_cov: Array
    phi: Array
    bias: Array
    q_mu: Array
    h_mu: Array
    v_mu: Array
    mu0_mean: Array
    mu0_cov: Array
    q_y: Array
    h_y: Array | None
    v_y: Array | None
    y0_mean: Array
    y0_cov: Array


def _validate_partial_info_inputs(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    initial_inventory: ArrayLike,
    covariance: ArrayLike,
    drift_transition: ArrayLike,
    drift_process_covariance: ArrayLike,
    drift_observation_matrix: ArrayLike,
    drift_observation_covariance: ArrayLike,
    initial_drift_mean: ArrayLike,
    initial_drift_covariance: ArrayLike,
    *,
    terminal_inventory: ArrayLike | None,
    target_inventory_path: ArrayLike | None,
    terminal_covariance: ArrayLike | None,
    drift_bias: ArrayLike | None,
    impact_process_covariance: ArrayLike | None,
    impact_observation_matrix: ArrayLike | None,
    impact_observation_covariance: ArrayLike | None,
    initial_impact_mean: ArrayLike | None,
    initial_impact_covariance: ArrayLike | None,
    cov_tol: float,
) -> _ValidatedPartialInfoInputs:
    """Validate, coerce, and unify dtypes for PartialInfoExecutionProblem arrays."""
    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    impact_dim = propagator.num_components * num_assets
    q0 = _coerce_asset_vector(initial_inventory, num_assets, "initial_inventory")
    cov_raw = _coerce_square_matrix(covariance, num_assets, "covariance")
    phi_raw = _coerce_square_matrix(drift_transition, num_assets, "drift_transition")
    q_mu_raw = _coerce_square_matrix(
        drift_process_covariance, num_assets, "drift_process_covariance"
    )
    h_mu_raw = _coerce_observation_matrix(
        drift_observation_matrix, num_assets, "drift_observation_matrix"
    )
    v_mu_raw = _coerce_square_matrix(
        drift_observation_covariance,
        h_mu_raw.shape[0],
        "drift_observation_covariance",
    )
    mu0_mean_raw = _coerce_asset_vector(
        initial_drift_mean, num_assets, "initial_drift_mean"
    )
    mu0_cov_raw = _coerce_square_matrix(
        initial_drift_covariance, num_assets, "initial_drift_covariance"
    )

    optionals = (
        terminal_inventory,
        target_inventory_path,
        terminal_covariance,
        drift_bias,
        impact_process_covariance,
        impact_observation_matrix,
        impact_observation_covariance,
        initial_impact_mean,
        initial_impact_covariance,
    )
    dtype = inexact_result_type(
        propagator.amplitudes,
        propagator.decay_rates,
        propagator.temporary_impact,
        propagator.permanent_impact,
        time_grid.times,
        q0,
        cov_raw,
        phi_raw,
        q_mu_raw,
        h_mu_raw,
        v_mu_raw,
        mu0_mean_raw,
        mu0_cov_raw,
        *(
            _real_inexact(item, "partial_info_input")
            for item in optionals
            if item is not None
        ),
    )

    q0_cast = q0.astype(dtype)
    target_path = _coerce_time_asset_path(
        target_inventory_path,
        num_steps + 1,
        num_assets,
        dtype,
        "target_inventory_path",
    )
    q_term = _resolve_terminal_target(
        terminal_inventory, target_inventory_path, target_path, num_assets, dtype
    )
    cov_cast = _validate_symmetric_psd(
        cov_raw.astype(dtype), "covariance", cov_tol, strict_pd=True
    )
    min_eig = HermitianSpectrum(cov_cast).minimum_eigenvalue.astype(dtype)
    drift_completion_scale = jnp.asarray(1.0 + 1.0e-12, dtype=dtype) / min_eig
    term_cov = (
        cov_cast
        if terminal_covariance is None
        else _validate_symmetric_psd(
            _coerce_square_matrix(
                terminal_covariance, num_assets, "terminal_covariance"
            ).astype(dtype),
            "terminal_covariance",
            cov_tol,
        )
    )
    bias_cast = (
        jnp.zeros((num_assets,), dtype=dtype)
        if drift_bias is None
        else _coerce_asset_vector(drift_bias, num_assets, "drift_bias").astype(dtype)
    )
    q_y_cast = (
        jnp.zeros((impact_dim, impact_dim), dtype=dtype)
        if impact_process_covariance is None
        else _validate_symmetric_psd(
            _coerce_square_matrix(
                impact_process_covariance, impact_dim, "impact_process_covariance"
            ).astype(dtype),
            "impact_process_covariance",
            cov_tol,
        )
    )
    h_y_cast, v_y_cast = _prepare_impact_observation_channel(
        impact_observation_matrix,
        impact_observation_covariance,
        num_assets,
        impact_dim,
        dtype,
        cov_tol,
    )
    y0_mean, y0_cov = _prepare_impact_prior(
        initial_impact_mean,
        initial_impact_covariance,
        propagator.num_components,
        num_assets,
        dtype,
        cov_tol,
    )
    return _ValidatedPartialInfoInputs(
        dtype=dtype,
        q0=q0_cast,
        q_term=q_term,
        target_path=target_path,
        cov=cov_cast,
        drift_completion_scale=drift_completion_scale,
        term_cov=term_cov,
        phi=phi_raw.astype(dtype),
        bias=bias_cast,
        q_mu=_validate_symmetric_psd(
            q_mu_raw.astype(dtype), "drift_process_covariance", cov_tol
        ),
        h_mu=h_mu_raw.astype(dtype),
        v_mu=_validate_symmetric_psd(
            v_mu_raw.astype(dtype),
            "drift_observation_covariance",
            cov_tol,
            strict_pd=True,
        ),
        mu0_mean=mu0_mean_raw.astype(dtype),
        mu0_cov=_validate_symmetric_psd(
            mu0_cov_raw.astype(dtype), "initial_drift_covariance", cov_tol
        ),
        q_y=q_y_cast,
        h_y=h_y_cast,
        v_y=v_y_cast,
        y0_mean=y0_mean,
        y0_cov=y0_cov,
    )


def _assemble_partial_info_lqg(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    validated: _ValidatedPartialInfoInputs,
    risk_aversion: float,
    terminal_penalty_weight: float,
    cov_tol: float,
    problem_id: str,
    /,
) -> tuple[CentralizedLQGProblem, Array, Array]:
    """Assemble the exact CentralizedLQGProblem and exogenous PSD offsets."""
    dtype = validated.dtype
    num_steps = time_grid.num_steps
    num_assets = propagator.num_assets
    (
        dynamics_matrices,
        control_matrices,
        dynamics_bias,
        process_noise_factors,
        process_noise_covariances,
    ) = _build_lqg_dynamics(
        propagator,
        time_grid,
        validated.phi,
        validated.bias,
        validated.q_y,
        validated.q_mu,
        dtype,
    )
    observation_matrices, measurement_covariances = _build_lqg_observations(
        propagator,
        num_steps,
        validated.h_mu,
        validated.v_mu,
        validated.h_y,
        validated.v_y,
        dtype,
    )
    (
        state_costs,
        control_costs,
        state_control_cross,
        state_linear,
        control_linear,
        stage_constants,
    ) = _build_lqg_stage_costs(
        propagator,
        time_grid,
        validated.cov,
        validated.drift_completion_scale,
        risk_aversion,
        validated.target_path,
        dtype,
    )
    terminal_state_cost, terminal_linear, terminal_constant = _build_lqg_terminal_cost(
        propagator,
        validated.q0,
        validated.q_term,
        terminal_penalty_weight,
        validated.term_cov,
        dtype,
    )
    belief_mean = jnp.concatenate(
        (validated.q0, validated.y0_mean, validated.mu0_mean), axis=0
    )
    belief_cov = _block_diag(
        (
            jnp.zeros((num_assets, num_assets), dtype=dtype),
            validated.y0_cov,
            validated.mu0_cov,
        ),
        dtype,
    )
    initial_belief = GaussianBelief(
        belief_mean,
        belief_cov,
        belief_id=f"{problem_id}:initial-belief",
        validation_tolerance=cov_tol,
    )
    lqg_problem = CentralizedLQGProblem(
        dynamics_matrices,
        control_matrices,
        process_noise_factors,
        process_noise_covariances,
        observation_matrices,
        measurement_covariances,
        initial_belief,
        state_costs,
        control_costs,
        terminal_state_cost,
        dynamics_bias=dynamics_bias,
        state_control_cross=state_control_cross,
        state_linear=state_linear,
        control_linear=control_linear,
        stage_constants=stage_constants,
        terminal_linear=terminal_linear,
        terminal_constant=terminal_constant,
        time_grid=time_grid,
        information_id=f"{problem_id}:information",
        problem_id=f"{problem_id}:lqg",
        covariance_tolerance=cov_tol,
    )
    offset_mean, offset_trace = _compute_lqg_cost_offsets(
        propagator,
        time_grid,
        validated.drift_completion_scale,
        risk_aversion,
        validated.phi,
        validated.bias,
        validated.q_mu,
        validated.q_y,
        validated.y0_mean,
        validated.y0_cov,
        validated.mu0_mean,
        validated.mu0_cov,
        dtype,
    )
    return lqg_problem, offset_mean, offset_trace


@final
class PartialInfoExecutionProblem(StrictModule):
    """Partial-information linear-Gaussian optimal execution problem.

    State vector is ``x_t = [q_t; y_{t,1}; ...; y_{t,K}; mu_t]`` where ``q_t``
    is asset inventory, ``y_{t,k}`` are volume-equivalent transient impact
    states such that pre-trade transient impact is ``sum_k G_k y_{t,k}``, and
    ``mu_t`` is a latent AR(1)/OU expected-drift vector. Binds directly onto
    :class:`phydrax.control.stochastic.CentralizedLQGProblem` via exact
    Lyapunov telescoping of transient impact and spectral Schur PSD completion
    of the risk-drift tradeoff.
    """

    propagator: MultiAssetTransientPropagator
    time_grid: TimeGrid
    lqg_problem: CentralizedLQGProblem
    initial_inventory: Array
    terminal_inventory: Array
    target_inventory_path: Array
    covariance: Array
    terminal_covariance: Array
    drift_transition: Array
    drift_bias: Array
    drift_process_covariance: Array
    impact_process_covariance: Array
    initial_impact_mean: Array
    initial_impact_covariance: Array
    initial_drift_mean: Array
    initial_drift_covariance: Array
    cost_offset_mean: Array
    cost_offset_trace: Array
    manipulation_evidence: MultiAssetManipulationEvidence
    physical_law: PhysicalLaw | None
    risk_aversion: float = eqx.field(static=True)
    terminal_penalty_weight: float = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        propagator: MultiAssetTransientPropagator,
        time_grid: TimeGrid,
        initial_inventory: ArrayLike,
        covariance: ArrayLike,
        risk_aversion: float,
        drift_transition: ArrayLike,
        drift_process_covariance: ArrayLike,
        drift_observation_matrix: ArrayLike,
        drift_observation_covariance: ArrayLike,
        initial_drift_mean: ArrayLike,
        initial_drift_covariance: ArrayLike,
        /,
        *,
        terminal_inventory: ArrayLike | None = None,
        target_inventory_path: ArrayLike | None = None,
        terminal_penalty_weight: float = 0.0,
        terminal_covariance: ArrayLike | None = None,
        drift_bias: ArrayLike | None = None,
        impact_process_covariance: ArrayLike | None = None,
        impact_observation_matrix: ArrayLike | None = None,
        impact_observation_covariance: ArrayLike | None = None,
        initial_impact_mean: ArrayLike | None = None,
        initial_impact_covariance: ArrayLike | None = None,
        physical_law: PhysicalLaw | None = None,
        problem_id: str = "partial-info-execution",
        covariance_tolerance: float = 1.0e-7,
    ) -> None:
        resolved_id = _identifier(problem_id, "problem_id")
        resolved_risk = _positive_float(risk_aversion, "risk_aversion")
        resolved_term_weight = _nonnegative_float(
            terminal_penalty_weight, "terminal_penalty_weight"
        )
        cov_tol = _nonnegative_float(covariance_tolerance, "covariance_tolerance")

        _validate_propagator_components_psd(propagator, cov_tol)
        manipulation = diagnose_multi_asset_manipulation(
            propagator, time_grid, tolerance=cov_tol
        )
        if not bool(np.asarray(manipulation.manipulation_free)):
            raise ValueError(
                "PartialInfoExecutionProblem requires a manipulation-free "
                "symmetric PSD transient propagator."
            )

        validated = _validate_partial_info_inputs(
            propagator,
            time_grid,
            initial_inventory,
            covariance,
            drift_transition,
            drift_process_covariance,
            drift_observation_matrix,
            drift_observation_covariance,
            initial_drift_mean,
            initial_drift_covariance,
            terminal_inventory=terminal_inventory,
            target_inventory_path=target_inventory_path,
            terminal_covariance=terminal_covariance,
            drift_bias=drift_bias,
            impact_process_covariance=impact_process_covariance,
            impact_observation_matrix=impact_observation_matrix,
            impact_observation_covariance=impact_observation_covariance,
            initial_impact_mean=initial_impact_mean,
            initial_impact_covariance=initial_impact_covariance,
            cov_tol=cov_tol,
        )
        lqg_problem, offset_mean, offset_trace = _assemble_partial_info_lqg(
            propagator,
            time_grid,
            validated,
            resolved_risk,
            resolved_term_weight,
            cov_tol,
            resolved_id,
        )

        self.propagator = propagator
        self.time_grid = time_grid
        self.lqg_problem = lqg_problem
        self.initial_inventory = validated.q0
        self.terminal_inventory = validated.q_term
        self.target_inventory_path = validated.target_path
        self.covariance = validated.cov
        self.terminal_covariance = validated.term_cov
        self.drift_transition = validated.phi
        self.drift_bias = validated.bias
        self.drift_process_covariance = validated.q_mu
        self.impact_process_covariance = validated.q_y
        self.initial_impact_mean = validated.y0_mean
        self.initial_impact_covariance = validated.y0_cov
        self.initial_drift_mean = validated.mu0_mean
        self.initial_drift_covariance = validated.mu0_cov
        self.cost_offset_mean = offset_mean
        self.cost_offset_trace = offset_trace
        self.manipulation_evidence = manipulation
        self.physical_law = physical_law
        self.risk_aversion = resolved_risk
        self.terminal_penalty_weight = resolved_term_weight
        self.problem_id = resolved_id


@final
class PartialInfoExecutionResult(StrictModule):
    """Exact centralized-LQG belief controller, Kalman schedule, and separation costs."""

    problem: PartialInfoExecutionProblem
    lqg_result: CentralizedLQGResult
    policy: BeliefFeedbackPolicy
    kalman_gains: Array
    feedback_gains: Array
    feedforward: Array
    posterior_covariances: Array
    predicted_covariances: Array
    expected_trade_schedule: Array
    expected_inventory_trajectory: Array
    expected_execution_cost: Array
    certainty_equivalent_cost: Array
    estimation_cost_premium: Array
    cost_offset: Array
    manipulation_evidence: MultiAssetManipulationEvidence
    valid: Array
    status: Array
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    physical_law_id: str | None = eqx.field(static=True)
    scope: str = eqx.field(static=True)


@checked
def solve_partial_info_execution_control(
    problem: PartialInfoExecutionProblem,
    /,
    *,
    policy_id: str | None = None,
    tolerance: float = 1.0e-9,
    cost_tolerance: float = 1.0e-10,
) -> PartialInfoExecutionResult:
    """Solve joint Kalman filtering and optimal execution via centralized belief LQG."""

    resolved_policy_id = (
        f"{problem.problem_id}:belief-policy"
        if policy_id is None
        else _identifier(policy_id, "policy_id")
    )
    lqg_result = finite_horizon_centralized_lqg(
        problem.lqg_problem,
        policy_id=resolved_policy_id,
        tolerance=tolerance,
        cost_tolerance=cost_tolerance,
    )
    dtype = lqg_result.expected_actions.dtype
    initial_mean = problem.lqg_problem.initial_belief.mean.astype(dtype)
    det_val = lqg_result.deterministic_result.value
    half = jnp.asarray(0.5, dtype=dtype)
    det_initial_value = (
        half * jnp.dot(initial_mean, det_val.matrices[0] @ initial_mean)
        + jnp.dot(det_val.linear[0], initial_mean)
        + det_val.constants[0]
    )
    offset_mean = problem.cost_offset_mean.astype(dtype)
    offset_trace = problem.cost_offset_trace.astype(dtype)
    total_offset = offset_mean + offset_trace
    expected_cost = lqg_result.initial_expected_cost.astype(dtype) - total_offset
    certainty_equivalent_cost = det_initial_value - offset_mean

    # Exact LQG separation estimation cost premium (partial-info minus full-info):
    # 0.5 * sum_t tr(P_{t|t} K_t^T (R_t + B_t^T S_{t+1} B_t) K_t) >= 0.
    lqg = problem.lqg_problem
    r_mats = lqg.control_costs.astype(dtype)
    b_mats = lqg.control_matrices.astype(dtype)
    s_next = det_val.matrices[1:].astype(dtype)
    k_gains = lqg_result.feedback_gain.astype(dtype)
    p_post = lqg_result.posterior_covariances.astype(dtype)
    h_mats = r_mats + jnp.swapaxes(b_mats, -1, -2) @ s_next @ b_mats
    khk = jnp.swapaxes(k_gains, -1, -2) @ h_mats @ k_gains
    estimation_premium = half * jnp.sum(ein.contract("tij,tji->t", p_post, khk))

    num_assets = problem.propagator.num_assets
    expected_trades = lqg_result.expected_actions
    expected_inventory = jnp.concatenate(
        (
            lqg_result.predicted_means[:, :num_assets],
            lqg_result.terminal_mean[None, :num_assets],
        ),
        axis=0,
    )
    valid = lqg_result.valid & problem.manipulation_evidence.manipulation_free
    law_id = None if problem.physical_law is None else problem.physical_law.law_id
    return PartialInfoExecutionResult(
        problem=problem,
        lqg_result=lqg_result,
        policy=lqg_result.policy,
        kalman_gains=lqg_result.kalman_gains,
        feedback_gains=lqg_result.feedback_gain,
        feedforward=lqg_result.feedforward,
        posterior_covariances=lqg_result.posterior_covariances,
        predicted_covariances=lqg_result.predicted_covariances,
        expected_trade_schedule=expected_trades,
        expected_inventory_trajectory=expected_inventory,
        expected_execution_cost=expected_cost,
        certainty_equivalent_cost=certainty_equivalent_cost,
        estimation_cost_premium=estimation_premium,
        cost_offset=total_offset,
        manipulation_evidence=problem.manipulation_evidence,
        valid=valid,
        status=lqg_result.status,
        live_trading=False,
        trade_emission=False,
        problem_id=problem.problem_id,
        physical_law_id=law_id,
        scope=_PARTIAL_INFO_SCOPE,
    )


@final
class PartialInfoExecutionRollout(StrictModule):
    """Pure-JAX closed-loop realization under the Kalman filter and belief policy."""

    trade_schedule: Array
    inventory_trajectory: Array
    latent_drift_trajectory: Array
    filtered_drift_trajectory: Array
    transient_impact_states: Array
    observations: Array
    posterior_means: Array
    total_realized_cost: Array
    impact_cost: Array
    risk_cost: Array
    drift_gain: Array
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)


def _rollout_single_path(
    problem: PartialInfoExecutionProblem,
    result: PartialInfoExecutionResult,
    init_state: Array,
    obs_noise: Array,
    proc_noise: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    lqg = problem.lqg_problem
    prop = problem.propagator
    num_assets = prop.num_assets
    num_comp = prop.num_components
    impact_dim = num_comp * num_assets
    dtype = init_state.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    lam = jnp.asarray(problem.risk_aversion, dtype=dtype)
    amplitudes = prop.amplitudes.astype(dtype)
    g0 = jnp.sum(amplitudes, axis=0)
    temp_impact = prop.temporary_impact.astype(dtype)
    perm_impact = prop.permanent_impact.astype(dtype)
    cov = problem.covariance.astype(dtype)
    term_cov = problem.terminal_covariance.astype(dtype)
    durations = problem.time_grid.durations.astype(dtype)
    targets = problem.target_inventory_path[1:].astype(dtype)
    init_belief_mean = lqg.initial_belief.mean.astype(dtype)

    stage_inputs = (
        lqg.dynamics_matrices.astype(dtype),
        lqg.control_matrices.astype(dtype),
        lqg.dynamics_bias.astype(dtype),
        lqg.process_noise_factors.astype(dtype),
        lqg.observation_matrices.astype(dtype),
        lqg.observation_bias.astype(dtype),
        result.kalman_gains.astype(dtype),
        result.feedback_gains.astype(dtype),
        result.feedforward.astype(dtype),
        durations,
        targets,
        obs_noise,
        proc_noise,
    )

    def _step(
        carry: tuple[Array, Array],
        stage: tuple[Array, ...],
    ) -> tuple[
        tuple[Array, Array],
        tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ]:
        state_t, pred_mean_t = carry
        (
            a_t,
            b_t,
            c_t,
            g_noise_t,
            obs_mat_t,
            obs_bias_t,
            kalman_t,
            gain_t,
            ff_t,
            dt_t,
            target_next,
            v_noise_t,
            w_noise_t,
        ) = stage
        obs_t = obs_mat_t @ state_t + obs_bias_t + v_noise_t
        innovation = obs_t - (obs_mat_t @ pred_mean_t + obs_bias_t)
        post_mean_t = pred_mean_t + kalman_t @ innovation
        action_t = gain_t @ post_mean_t + ff_t

        next_state = a_t @ state_t + b_t @ action_t + c_t + g_noise_t @ w_noise_t
        next_pred_mean = a_t @ post_mean_t + b_t @ action_t + c_t

        q_next = state_t[:num_assets] + action_t
        y_t = state_t[num_assets : num_assets + impact_dim].reshape(
            (num_comp, num_assets)
        )
        mu_t = state_t[num_assets + impact_dim :]
        pre_impact_t = jnp.sum(ein.contract("kij,kj->ki", amplitudes, y_t), axis=0)
        step_trans = jnp.dot(action_t, pre_impact_t + half * (g0 @ action_t))
        step_temp = jnp.dot(action_t, temp_impact @ action_t)
        inv_err = q_next - target_next
        step_risk = lam * dt_t * jnp.dot(inv_err, cov @ inv_err)
        step_drift = dt_t * jnp.dot(q_next, mu_t)
        outputs = (
            action_t,
            next_state,
            obs_t,
            post_mean_t,
            step_trans,
            step_temp,
            step_risk,
            step_drift,
        )
        return (next_state, next_pred_mean), outputs

    _, scanned = jax.lax.scan(_step, (init_state, init_belief_mean), stage_inputs)
    (
        trades,
        next_states,
        observations,
        posterior_means,
        trans_costs,
        temp_costs,
        risk_costs,
        drift_gains,
    ) = scanned
    states = jnp.concatenate((init_state[None, :], next_states), axis=0)
    inventory = states[:, :num_assets]
    y_traj = states[:, num_assets : num_assets + impact_dim].reshape(
        (problem.time_grid.num_steps + 1, num_comp, num_assets)
    )
    impact_states = ein.contract("kij,tkj->tki", amplitudes, y_traj)
    latent_drift = states[:, num_assets + impact_dim :]
    filtered_drift = posterior_means[:, num_assets + impact_dim :]

    delta_q = inventory[-1] - inventory[0]
    perm_cost = half * jnp.dot(delta_q, perm_impact @ delta_q)
    term_err = inventory[-1] - problem.terminal_inventory.astype(dtype)
    term_risk = jnp.asarray(problem.terminal_penalty_weight, dtype=dtype) * jnp.dot(
        term_err, term_cov @ term_err
    )
    impact_cost = jnp.sum(trans_costs) + jnp.sum(temp_costs) + perm_cost
    risk_cost = jnp.sum(risk_costs) + term_risk
    drift_gain = jnp.sum(drift_gains)
    total_cost = impact_cost + risk_cost - drift_gain
    return (
        trades,
        inventory,
        latent_drift,
        filtered_drift,
        impact_states,
        observations,
        posterior_means,
        total_cost,
        impact_cost,
        risk_cost,
        drift_gain,
    )


@checked
def rollout_partial_info_execution(
    problem: PartialInfoExecutionProblem,
    result: PartialInfoExecutionResult,
    observation_noise: ArrayLike,
    process_noise: ArrayLike,
    /,
    *,
    initial_state: ArrayLike | None = None,
) -> PartialInfoExecutionRollout:
    """Roll out the Kalman filter and belief-feedback execution controller in pure JAX.

    ``observation_noise`` has shape ``batch_shape + (horizon, observation_size)``
    matching ``v_t`` in ``o_t = C_t x_t + d_t + v_t``. ``process_noise`` has
    shape ``batch_shape + (horizon, process_noise_size)`` matching ``w_t`` in
    ``x_{t+1} = A_t x_t + B_t u_t + c_t + G_t w_t``. Optional ``initial_state``
    defaults to the prior belief mean and accepts shape ``batch_shape + (state_size,)``.
    """

    if result.problem_id != problem.problem_id:
        raise ValueError("result belongs to a different PartialInfoExecutionProblem.")
    lqg = problem.lqg_problem
    horizon = lqg.horizon
    obs_size = lqg.observation_size
    noise_size = lqg.process_noise_size
    state_size = lqg.state_size

    obs_arr = _real_inexact(observation_noise, "observation_noise")
    proc_arr = _real_inexact(process_noise, "process_noise")
    if obs_arr.ndim < 2 or obs_arr.shape[-2:] != (horizon, obs_size):
        raise ValueError(
            f"observation_noise must end in shape ({horizon}, {obs_size}); "
            f"got {obs_arr.shape}."
        )
    if proc_arr.ndim < 2 or proc_arr.shape[-2:] != (horizon, noise_size):
        raise ValueError(
            f"process_noise must end in shape ({horizon}, {noise_size}); "
            f"got {proc_arr.shape}."
        )
    batch_shape = obs_arr.shape[:-2]
    if proc_arr.shape[:-2] != batch_shape:
        raise ValueError(
            "observation_noise and process_noise must share leading batch shape; "
            f"got {batch_shape} and {proc_arr.shape[:-2]}."
        )
    dtype_inputs: list[ArrayLike] = [
        lqg.dynamics_matrices,
        result.kalman_gains,
        obs_arr,
        proc_arr,
    ]
    if initial_state is not None:
        dtype_inputs.append(_real_inexact(initial_state, "initial_state"))
    dtype = inexact_result_type(*dtype_inputs)

    obs_cast = obs_arr.astype(dtype)
    proc_cast = proc_arr.astype(dtype)
    if initial_state is None:
        init_cast = jnp.broadcast_to(
            lqg.initial_belief.mean.astype(dtype), batch_shape + (state_size,)
        )
    else:
        init_raw = _real_inexact(initial_state, "initial_state").astype(dtype)
        if init_raw.shape != batch_shape + (state_size,):
            raise ValueError(
                f"initial_state must have shape {batch_shape + (state_size,)}; "
                f"got {init_raw.shape}."
            )
        init_cast = init_raw

    if not batch_shape:
        outputs = _rollout_single_path(problem, result, init_cast, obs_cast, proc_cast)
    else:
        flat_batch = int(np.prod(batch_shape))
        outputs = jax.vmap(
            lambda x0, vn, wn: _rollout_single_path(problem, result, x0, vn, wn)
        )(
            init_cast.reshape((flat_batch, state_size)),
            obs_cast.reshape((flat_batch, horizon, obs_size)),
            proc_cast.reshape((flat_batch, horizon, noise_size)),
        )
        outputs = tuple(value.reshape(batch_shape + value.shape[1:]) for value in outputs)

    (
        trades,
        inventory,
        latent_drift,
        filtered_drift,
        impact_states,
        observations,
        posterior_means,
        total_cost,
        impact_cost,
        risk_cost,
        drift_gain,
    ) = outputs
    return PartialInfoExecutionRollout(
        trade_schedule=trades,
        inventory_trajectory=inventory,
        latent_drift_trajectory=latent_drift,
        filtered_drift_trajectory=filtered_drift,
        transient_impact_states=impact_states,
        observations=observations,
        posterior_means=posterior_means,
        total_realized_cost=total_cost,
        impact_cost=impact_cost,
        risk_cost=risk_cost,
        drift_gain=drift_gain,
        live_trading=False,
        trade_emission=False,
    )


__all__ = [
    "ExecutionSolverBackend",
    "ManipulationCertificateStatus",
    "MultiAssetManipulationEvidence",
    "MultiAssetTransientImpactPath",
    "MultiAssetTransientPropagator",
    "PartialInfoExecutionProblem",
    "PartialInfoExecutionResult",
    "PartialInfoExecutionRollout",
    "TerminalInventoryMode",
    "TransientExecutionModel",
    "TransientExecutionPlan",
    "TransientExecutionResult",
    "diagnose_multi_asset_manipulation",
    "propagate_multi_asset_impact",
    "rollout_partial_info_execution",
    "solve_partial_info_execution_control",
    "solve_transient_execution_control",
]
