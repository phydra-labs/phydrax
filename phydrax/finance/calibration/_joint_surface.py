#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Joint index-volatility calibration, incremental factor graphs, and IFT quote Greeks.

All models, forward pricers, incremental factor graphs, and implicit-sensitivity
routines in this module are market-agnostic mathematical infrastructure bound
strictly to ``PricingLaw`` with explicit ``candidate_only = True`` and
``live_trading = False`` governance non-claims.
"""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._interpolation import linear_interpolate
from ..._polynomial._orthogonal import legendre_rule_data
from ..._strict import StrictModule
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    GeneralizedLSMR,
    LinearSolvePolicy,
    LinearSystem,
    MINRES,
    solve as solve_linear,
    TolerancePolicy,
)
from ...optim import (
    add_incremental_factor,
    DenseNewtonDogleg,
    implicit_least_squares,
    IncrementalFactorUpdate,
    IncrementalResidualGraph,
    least_squares,
    LevenbergMarquardt,
    minimize,
    OptimizationTermination,
    ParameterBlock,
    prepare_incremental_factor_graph,
    ResidualBlock,
    ResidualGraphProblem,
    update_incremental_factor_graph,
)
from ...stochastic._cubature_path import WienerCubaturePathData
from ...stochastic._signature_recurrent import SignatureRecurrentState
from ...typing import checked, ConvertibleToArray, parse, PRNGKey, PyTree
from ..contracts._options import OptionType
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ..models._diffusion import Black76Model, BlackScholesModel
from ..models._rough import (
    evaluate_signature_volatility_cubature,
    fit_markovian_rough_lift,
    MarkovianRoughLift,
    PathDependentVolatilityModel,
    RoughBergomiModel,
    RoughPathBatch,
    SignatureCubatureEvaluation,
    SignatureVolatilityModel,
    simulate_pdv_paths,
    simulate_rough_bergomi_paths,
    simulate_signature_volatility_paths,
)
from ..valuation._analytic import (
    evaluate_black76_european,
    evaluate_black_scholes_european,
    invert_black_scholes_implied_volatility,
)
from ..valuation._sensitivity import (
    evaluate_implicit_greeks,
    GreekRequest,
    GreekResult,
)
from ._calibration import (
    CalibrationStatus,
    evaluate_observation_arbitrage,
    ObservationArbitrageEvidence,
)
from ._surface import (
    evaluate_surface_arbitrage,
    SurfaceArbitrageEvidence,
    SVIParameters,
    SVISlice,
    SVISurface,
    VolatilityObservationSet,
)


type JointVolModelKind = Literal["rough_bergomi", "signature_vol", "pdv"]
type SignatureEvaluationMode = Literal["mc", "cubature"]
type CalibratedGreekRoute = Literal["implicit_stationarity", "implicit_least_squares"]
type JointVolModel = (
    RoughBergomiModel | SignatureVolatilityModel | PathDependentVolatilityModel
)


_DEFAULT_VOL_INDEX_WINDOW = 30.0 / 365.0
_DEFAULT_VIX_QUADRATURE_NODES = 8
_DEFAULT_BERNSTEIN_FACTORS = 12
_DEFAULT_ATM_SKEW_SHIFT = 0.02
_MIN_VEGA_FLOOR = 1.0e-4
_LSMC_RIDGE = 1.0e-8


def _scalar_float(
    value: ArrayLike,
    name: str,
    /,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.shape != ():
        raise ValueError(f"{name} must be scalar.")
    invalid = ~jnp.isfinite(array)
    if positive:
        invalid = invalid | (array <= 0.0)
    elif nonnegative:
        invalid = invalid | (array < 0.0)
    return eqx.error_if(array, invalid, f"{name} is outside its admissible domain.")


def _vector_float(
    value: ConvertibleToArray,
    name: str,
    /,
    *,
    min_size: int = 1,
    expected_size: int | None = None,
    positive: bool = False,
    nonnegative: bool = False,
) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.ndim != 1 or array.size < min_size:
        raise ValueError(f"{name} must be a 1D vector with at least {min_size} entries.")
    if expected_size is not None and array.size != expected_size:
        raise ValueError(f"{name} must have length {expected_size}; got {array.size}.")
    invalid = jnp.any(~jnp.isfinite(array))
    if positive:
        invalid = invalid | jnp.any(array <= 0.0)
    elif nonnegative:
        invalid = invalid | jnp.any(array < 0.0)
    return eqx.error_if(array, invalid, f"{name} contains invalid entries.")


def _bool_vector(
    value: ConvertibleToArray | None,
    expected_size: int,
    name: str,
    /,
    *,
    default: bool = True,
) -> Array:
    if value is None:
        return jnp.full((expected_size,), default, dtype=jnp.bool_)
    array = jnp.asarray(value, dtype=jnp.bool_)
    if array.shape != (expected_size,):
        raise ValueError(f"{name} must have shape ({expected_size},).")
    return array


def _positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return value


def _positive_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _nonnegative_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return resolved


def _inverse_softplus(value: Array) -> Array:
    clamped = jnp.maximum(value, 1.0e-8)
    return jnp.where(clamped > 20.0, clamped, jnp.log(jnp.expm1(clamped)))


def _inverse_sigmoid(probability: Array) -> Array:
    clipped = jnp.clip(probability, 1.0e-6, 1.0 - 1.0e-6)
    return jnp.log(clipped / (1.0 - clipped))


def _smooth_positive_floor(value: Array, floor: float, smoothness: float) -> Array:
    return floor + smoothness * jax.nn.softplus((value - floor) / smoothness)


def _bs_price_and_vega(
    spot: Array,
    strikes: Array,
    expiries: Array,
    rate: Array,
    dividend: Array,
    volatilities: Array,
    is_call: Array,
) -> tuple[Array, Array]:
    """Compute vectorized Black-Scholes call/put prices and vegas."""
    calls = jax.vmap(
        lambda strike, expiry, vol: (
            evaluate_black_scholes_european(
                BlackScholesModel(vol),
                spot,
                strike,
                expiry,
                rate,
                dividend_yield=dividend,
                option_type=OptionType.CALL,
            ).value
        )
    )(strikes, expiries, volatilities)
    discount = jnp.exp(-rate * expiries)
    carry = jnp.exp(-dividend * expiries)
    puts = calls - spot * carry + strikes * discount
    prices = jnp.where(is_call, calls, puts)
    forward = spot * jnp.exp((rate - dividend) * expiries)
    root_t = jnp.sqrt(expiries)
    total = volatilities * root_t
    d1 = (jnp.log(forward / strikes) + 0.5 * total**2) / total
    vegas = discount * forward * root_t * jnp.exp(-0.5 * d1**2) / jnp.sqrt(2.0 * jnp.pi)
    return prices, vegas


def _call_prices_from_mixed(
    prices: Array,
    spot: Array,
    strikes: Array,
    expiries: Array,
    rate: Array,
    dividend: Array,
    is_call: Array,
) -> Array:
    """Map mixed call/put option prices to equivalent call prices by put-call parity."""
    discount = jnp.exp(-rate * expiries)
    carry = jnp.exp(-dividend * expiries)
    return jnp.where(is_call, prices, prices + spot * carry - strikes * discount)


def _resolve_calibration_status(
    finite: Array,
    converged: Array,
    arbitrage_free: Array,
) -> CalibrationStatus:
    flags = (finite, converged, arbitrage_free)
    if any(isinstance(flag, jax.core.Tracer) for flag in flags):
        return CalibrationStatus.SUCCESS
    if not bool(finite):
        return CalibrationStatus.NONFINITE
    if not bool(arbitrage_free):
        return CalibrationStatus.STATIC_ARBITRAGE
    if not bool(converged):
        return CalibrationStatus.OPTIMIZER_FAILED
    return CalibrationStatus.SUCCESS


# ---------------------------------------------------------------------------
# Part 1: Joint Index-Volatility Surface Calibration
# ---------------------------------------------------------------------------


def _bernstein_rough_lift(
    hurst: Array,
    horizon: Array,
    num_factors: int,
    *,
    compute_error_diagnostics: bool = True,
) -> MarkovianRoughLift:
    """Closed-form C^inf positive SOE lift with exact left-tail mass correction."""
    min_time = 1.0e-3 * horizon
    u_nodes = jnp.linspace(
        jnp.log(1.0e-4 / horizon),
        jnp.log(5.0e3 / horizon),
        num_factors,
        dtype=jnp.float64,
    )
    du = u_nodes[1] - u_nodes[0]
    nodes = jnp.exp(u_nodes)
    x_left = jnp.exp(u_nodes[0] - 0.5 * du)
    alpha = hurst + 0.5
    beta = 0.5 - hurst
    norm_const = jsp.gamma(alpha) * jsp.gamma(beta)
    weights = du * (nodes**beta) / norm_const
    weights = weights.at[0].add((x_left**beta / beta) / norm_const)

    if not compute_error_diagnostics:
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        return MarkovianRoughLift(
            hurst,
            horizon,
            min_time,
            weights,
            nodes,
            l2_kernel_error=zero,
            relative_l2_error=zero,
            max_grid_error=zero,
            converged=True,
        )

    rule = legendre_rule_data(32)
    log_lo = jnp.log(min_time)
    log_hi = jnp.log(horizon)
    half_span = 0.5 * (log_hi - log_lo)
    t_grid = jnp.exp(half_span * rule.nodes + 0.5 * (log_lo + log_hi))
    dt_weights = half_span * rule.weights * t_grid
    k_true = (t_grid ** (hurst - 0.5)) / jsp.gamma(alpha)
    k_approx = ein.contract(
        "mk,k->m", jnp.exp(-t_grid[:, None] * nodes[None, :]), weights
    )
    diff = k_approx - k_true
    l2_err = jnp.sqrt(jnp.maximum(jnp.sum(dt_weights * (diff**2)), 0.0))
    k_norm = jnp.sqrt(
        (horizon ** (2.0 * hurst) - min_time ** (2.0 * hurst))
        / (2.0 * hurst * (jsp.gamma(alpha) ** 2))
    )
    return MarkovianRoughLift(
        hurst,
        horizon,
        min_time,
        weights,
        nodes,
        l2_kernel_error=l2_err,
        relative_l2_error=l2_err / k_norm,
        max_grid_error=jnp.max(jnp.abs(diff)),
        converged=True,
    )


def _group_unique_times(
    times: Array,
) -> tuple[Array, Array]:
    """Return sorted unique host times and per-entry int32 index mapping."""
    host = np.asarray(times, dtype=np.float64)
    if host.size == 0:
        return jnp.empty((0,), dtype=jnp.float64), jnp.empty((0,), dtype=jnp.int32)
    unique, inverse = np.unique(host, return_inverse=True)
    return jnp.asarray(unique, dtype=jnp.float64), jnp.asarray(inverse, dtype=jnp.int32)


def _build_simulation_times(
    unique_idx_expiries: Array,
    unique_vol_expiries: Array,
    window: Array,
    horizon_total: Array,
    num_steps: int,
) -> Array:
    """Construct a host time grid aligned with every option and VIX expiry knot."""
    horizon_host = float(np.asarray(horizon_total, dtype=np.float64))
    idx_host = np.asarray(unique_idx_expiries, dtype=np.float64)
    vol_host = np.asarray(unique_vol_expiries, dtype=np.float64)
    win_host = float(np.asarray(window, dtype=np.float64))
    raw_exact = np.sort(
        np.concatenate(
            (
                np.asarray([0.0, horizon_host], dtype=np.float64),
                idx_host,
                vol_host,
                vol_host + win_host,
            )
        )
    )
    exact_tol = 1.0e-12 * max(horizon_host, 1.0)
    exact_knots = [float(raw_exact[0])]
    for knot in raw_exact[1:]:
        if float(knot) - exact_knots[-1] > exact_tol:
            exact_knots.append(float(knot))
    exact_knots[-1] = horizon_host
    exact_arr = np.asarray(exact_knots, dtype=np.float64)

    base_grid = np.linspace(0.0, horizon_host, num_steps + 1, dtype=np.float64)
    merge_tol = 1.0e-9 * max(horizon_host, 1.0)
    dist = np.min(np.abs(base_grid[:, None] - exact_arr[None, :]), axis=1)
    kept_base = base_grid[dist > merge_tol]
    merged = np.sort(np.concatenate((exact_arr, kept_base)))
    return jnp.asarray(merged, dtype=jnp.float64)


@final
class JointIndexVolatilityQuotes(StrictModule):
    """Simultaneous synthetic index-option and volatility-index quote strip."""

    spot: Array
    rate: Array
    dividend_yield: Array
    index_expiries: Array
    index_strikes: Array
    index_implied_volatilities: Array
    index_is_call: Array
    index_weights: Array
    vol_index_future_expiries: Array
    vol_index_futures: Array
    vol_index_future_weights: Array
    vol_index_option_expiries: Array
    vol_index_option_strikes: Array
    vol_index_option_prices: Array
    vol_index_option_is_call: Array
    vol_index_option_weights: Array
    vol_index_window: Array
    index_quote_count: int = eqx.field(static=True)
    vol_future_count: int = eqx.field(static=True)
    vol_option_count: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        spot: ArrayLike,
        rate: ArrayLike,
        index_expiries: ConvertibleToArray,
        index_strikes: ConvertibleToArray,
        index_implied_volatilities: ConvertibleToArray,
        vol_index_future_expiries: ConvertibleToArray,
        vol_index_futures: ConvertibleToArray,
        dividend_yield: ArrayLike = 0.0,
        index_is_call: ConvertibleToArray | None = None,
        index_weights: ConvertibleToArray | None = None,
        vol_index_future_weights: ConvertibleToArray | None = None,
        vol_index_option_expiries: ConvertibleToArray = (),
        vol_index_option_strikes: ConvertibleToArray = (),
        vol_index_option_prices: ConvertibleToArray = (),
        vol_index_option_is_call: ConvertibleToArray | None = None,
        vol_index_option_weights: ConvertibleToArray | None = None,
        vol_index_window: ArrayLike = _DEFAULT_VOL_INDEX_WINDOW,
    ) -> None:
        self.spot = _scalar_float(spot, "spot", positive=True)
        self.rate = _scalar_float(rate, "rate")
        self.dividend_yield = _scalar_float(dividend_yield, "dividend_yield")
        idx_exp = _vector_float(
            index_expiries, "index_expiries", min_size=5, positive=True
        )
        n_idx = idx_exp.size
        idx_k = _vector_float(
            index_strikes, "index_strikes", expected_size=n_idx, positive=True
        )
        idx_iv = _vector_float(
            index_implied_volatilities,
            "index_implied_volatilities",
            expected_size=n_idx,
            positive=True,
        )
        idx_w = (
            jnp.ones((n_idx,), dtype=jnp.float64)
            if index_weights is None
            else _vector_float(
                index_weights, "index_weights", expected_size=n_idx, positive=True
            )
        )
        vf_exp = _vector_float(
            vol_index_future_expiries,
            "vol_index_future_expiries",
            min_size=1,
            positive=True,
        )
        n_vf = vf_exp.size
        vf_val = _vector_float(
            vol_index_futures, "vol_index_futures", expected_size=n_vf, positive=True
        )
        vf_w = (
            jnp.ones((n_vf,), dtype=jnp.float64)
            if vol_index_future_weights is None
            else _vector_float(
                vol_index_future_weights,
                "vol_index_future_weights",
                expected_size=n_vf,
                positive=True,
            )
        )
        vo_exp = _vector_float(
            vol_index_option_expiries,
            "vol_index_option_expiries",
            min_size=0,
            positive=True,
        )
        n_vo = vo_exp.size
        vo_k = _vector_float(
            vol_index_option_strikes,
            "vol_index_option_strikes",
            min_size=0,
            expected_size=n_vo,
            positive=True,
        )
        vo_p = _vector_float(
            vol_index_option_prices,
            "vol_index_option_prices",
            min_size=0,
            expected_size=n_vo,
            nonnegative=True,
        )
        vo_w = (
            jnp.ones((n_vo,), dtype=jnp.float64)
            if vol_index_option_weights is None
            else _vector_float(
                vol_index_option_weights,
                "vol_index_option_weights",
                min_size=0,
                expected_size=n_vo,
                positive=True,
            )
        )
        self.index_expiries = idx_exp
        self.index_strikes = idx_k
        self.index_implied_volatilities = idx_iv
        self.index_is_call = _bool_vector(index_is_call, n_idx, "index_is_call")
        self.index_weights = idx_w
        self.vol_index_future_expiries = vf_exp
        self.vol_index_futures = vf_val
        self.vol_index_future_weights = vf_w
        self.vol_index_option_expiries = vo_exp
        self.vol_index_option_strikes = vo_k
        self.vol_index_option_prices = vo_p
        self.vol_index_option_is_call = _bool_vector(
            vol_index_option_is_call, n_vo, "vol_index_option_is_call"
        )
        self.vol_index_option_weights = vo_w
        self.vol_index_window = _scalar_float(
            vol_index_window, "vol_index_window", positive=True
        )
        self.index_quote_count = n_idx
        self.vol_future_count = n_vf
        self.vol_option_count = n_vo

    def index_log_moneyness(self) -> Array:
        forward = self.spot * jnp.exp(
            (self.rate - self.dividend_yield) * self.index_expiries
        )
        return jnp.log(self.index_strikes / forward)

    def as_observation_set(
        self, implied_volatilities: ArrayLike | None = None, /
    ) -> VolatilityObservationSet:
        vols = (
            self.index_implied_volatilities
            if implied_volatilities is None
            else implied_volatilities
        )
        return VolatilityObservationSet(
            self.index_expiries,
            self.index_log_moneyness(),
            vols,
            weights=self.index_weights,
        )


@final
class JointIndexVolatilityCalibrationPlan(StrictModule):
    """Governance and numerical plan for joint index-volatility calibration."""

    model_kind: JointVolModelKind = eqx.field(static=True)
    pricing_law: PricingLaw = eqx.field(static=True)
    num_paths: int = eqx.field(static=True)
    num_steps: int = eqx.field(static=True)
    num_soe_factors: int = eqx.field(static=True)
    signature_depth: int = eqx.field(static=True)
    signature_mode: SignatureEvaluationMode = eqx.field(static=True)
    substeps_per_segment: int = eqx.field(static=True)
    vol_index_weight_scale: float = eqx.field(static=True)
    maximum_steps: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    initial_damping: float = eqx.field(static=True)
    fail_on_arbitrage: bool = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model_kind: JointVolModelKind,
        pricing_law: PricingLaw,
        /,
        *,
        num_paths: int = 1024,
        num_steps: int = 48,
        num_soe_factors: int = _DEFAULT_BERNSTEIN_FACTORS,
        signature_depth: int = 2,
        signature_mode: SignatureEvaluationMode = "mc",
        substeps_per_segment: int = 4,
        vol_index_weight_scale: float = 1.0,
        maximum_steps: int = 60,
        tolerance: float = 1.0e-7,
        initial_damping: float = 1.0e-2,
        fail_on_arbitrage: bool = True,
    ) -> None:
        resolved_kind = parse(model_kind, JointVolModelKind, "model_kind")
        resolved_sig_mode = parse(
            signature_mode, SignatureEvaluationMode, "signature_mode"
        )
        if not isinstance(fail_on_arbitrage, bool):
            raise TypeError("fail_on_arbitrage must be boolean.")
        paths_ = _positive_int(num_paths, "num_paths", minimum=16)
        steps_ = _positive_int(num_steps, "num_steps", minimum=8)
        soe_ = _positive_int(num_soe_factors, "num_soe_factors", minimum=4)
        depth_ = _positive_int(signature_depth, "signature_depth", minimum=1)
        substeps_ = _positive_int(substeps_per_segment, "substeps_per_segment", minimum=1)
        vol_scale_ = _positive_float(vol_index_weight_scale, "vol_index_weight_scale")
        max_steps_ = _positive_int(maximum_steps, "maximum_steps", minimum=1)
        tol_ = _positive_float(tolerance, "tolerance")
        damp_ = _positive_float(initial_damping, "initial_damping")

        self.model_kind = resolved_kind
        self.pricing_law = pricing_law
        self.num_paths = paths_
        self.num_steps = steps_
        self.num_soe_factors = soe_
        self.signature_depth = depth_
        self.signature_mode = resolved_sig_mode
        self.substeps_per_segment = substeps_
        self.vol_index_weight_scale = vol_scale_
        self.maximum_steps = max_steps_
        self.tolerance = tol_
        self.initial_damping = damp_
        self.fail_on_arbitrage = fail_on_arbitrage
        self.candidate_only = True
        self.live_trading = False
        self.plan_id = canonical_fingerprint(
            {
                "kind": "joint-index-vol-calibration-plan",
                "model_kind": resolved_kind,
                "pricing_law_id": pricing_law.law_id,
                "num_paths": paths_,
                "num_steps": steps_,
                "num_soe_factors": soe_,
                "signature_depth": depth_,
                "signature_mode": resolved_sig_mode,
                "substeps_per_segment": substeps_,
                "vol_index_weight_scale": vol_scale_,
                "maximum_steps": max_steps_,
                "tolerance": tol_,
                "initial_damping": damp_,
                "fail_on_arbitrage": fail_on_arbitrage,
            }
        )


@final
class JointIndexVolatilityEvaluation(StrictModule):
    """Forward pricing output for a joint index-option and volatility-index strip."""

    index_prices: Array
    index_implied_volatilities: Array
    vol_index_futures: Array
    vol_index_option_prices: Array
    atm_skew_expiries: Array
    atm_skews: Array
    atm_skew_power_law_exponent: Array
    lift: MarkovianRoughLift | None
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)


@final
class JointIndexVolatilityCalibrationResult(StrictModule):
    """Auditable joint index-option and volatility-index calibration result."""

    model: JointVolModel
    raw_parameters: Array
    fitted_index_prices: Array
    fitted_index_implied_volatilities: Array
    fitted_vol_index_futures: Array
    fitted_vol_index_option_prices: Array
    residuals: Array
    index_iv_rmse: Array
    vol_index_future_rmse: Array
    vol_index_option_rmse: Array
    atm_skew_expiries: Array
    atm_skews: Array
    atm_skew_power_law_exponent: Array
    arbitrage: ObservationArbitrageEvidence
    objective: Array
    iterations: Array
    optimizer_status: Array
    converged: Array
    lift: MarkovianRoughLift | None
    evidence_binding: FinanceEvidenceBinding | None
    model_kind: JointVolModelKind = eqx.field(static=True)
    pricing_law_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    status: CalibrationStatus = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)


def _martingale_adjusted_spots(
    spot_paths_at_t: Array,
    spot: Array,
    rate: Array,
    dividend: Array,
    expiries: Array,
    weights: Array | None = None,
) -> Array:
    """Multiplicative martingale control variate enforcing exact risk-neutral forward."""
    forwards = spot * jnp.exp((rate - dividend) * expiries)
    if weights is None:
        means = jnp.mean(spot_paths_at_t, axis=1)
    else:
        means = ein.contract("ep,p->e", spot_paths_at_t, weights)
    scale = forwards / jnp.maximum(means, jnp.finfo(jnp.float64).tiny)
    return spot_paths_at_t * scale[:, None]


def _price_index_options_from_spots(
    adjusted_spots: Array,
    idx_to_e: Array,
    strikes: Array,
    expiries: Array,
    rate: Array,
    is_call: Array,
    weights: Array | None = None,
) -> Array:
    """Evaluate discounted European index option prices from simulated/cubature spots."""
    spot_q = adjusted_spots[idx_to_e]  # (N_idx, P)
    sign = jnp.where(is_call, 1.0, -1.0)[:, None]
    payoffs = jnp.maximum(sign * (spot_q - strikes[:, None]), 0.0)
    discount = jnp.exp(-rate * expiries)
    if weights is None:
        return discount * jnp.mean(payoffs, axis=1)
    return discount * ein.contract("qp,p->q", payoffs, weights)


def _price_romano_touzi_cubature(
    cub_eval: SignatureCubatureEvaluation,
    model: SignatureVolatilityModel,
    unique_expiries: Array,
    idx_to_e: Array,
    spot: Array,
    strikes: Array,
    expiries: Array,
    rate: Array,
    dividend: Array,
    is_call: Array,
) -> Array:
    """Exact Romano-Touzi conditional Black-76 pricing on 1D Wiener cubature paths."""
    times = cub_eval.times
    dt = jnp.diff(times)
    var_mid = 0.5 * (cub_eval.variance_paths[:, :-1] + cub_eval.variance_paths[:, 1:])
    cum_iv = jnp.concatenate(
        (
            jnp.zeros((cub_eval.weights.size, 1), dtype=jnp.float64),
            jnp.cumsum(var_mid * dt[None, :], axis=1),
        ),
        axis=1,
    )
    log_spot_e = linear_interpolate(
        times, jnp.log(cub_eval.spot_paths), unique_expiries, axis=1
    ).values
    cond_fwd_e = _martingale_adjusted_spots(
        jnp.exp(log_spot_e), spot, rate, dividend, unique_expiries, cub_eval.weights
    )
    iv_e = jnp.maximum(
        linear_interpolate(times, cum_iv, unique_expiries, axis=1).values,
        1.0e-12,
    )
    res_var_e = jnp.maximum((1.0 - model.correlation**2) * iv_e, 1.0e-12)
    cond_vol_e = jnp.sqrt(res_var_e / unique_expiries[:, None])

    fwd_q = cond_fwd_e[idx_to_e]  # (N_idx, P)
    vol_q = cond_vol_e[idx_to_e]  # (N_idx, P)
    disc_q = jnp.exp(-rate * expiries)

    def _one_quote(
        fwd_p: Array, vol_p: Array, strike: Array, expiry: Array, disc: Array, call: Array
    ) -> Array:
        calls = jax.vmap(
            lambda f, v: (
                evaluate_black76_european(
                    Black76Model(v), f, strike, expiry, disc, option_type=OptionType.CALL
                ).value
            )
        )(fwd_p, vol_p)
        puts = calls - disc * (fwd_p - strike)
        chosen = jnp.where(call, calls, puts)
        return ein.contract("p,p->", cub_eval.weights, chosen)

    return jax.vmap(_one_quote)(fwd_q, vol_q, strikes, expiries, disc_q, is_call)


def _vol_index_rough_bergomi(
    model: RoughBergomiModel,
    lift: MarkovianRoughLift,
    batch: RoughPathBatch,
    vol_expiries: Array,
    window: Array,
) -> Array:
    """Exact conditional SOE Markovian VIX_T = sqrt((1/Delta) E[int V_s ds | F_T])."""
    if batch.factor_states is None:
        raise ValueError("Rough Bergomi SOE path batch must expose factor_states.")
    rule = legendre_rule_data(_DEFAULT_VIX_QUADRATURE_NODES)
    u = 0.5 * (rule.nodes + 1.0)
    w = 0.5 * rule.weights
    tau = window * u  # (Q,)
    s_grid = vol_expiries[:, None] + tau[None, :]  # (V, Q)

    y_at_t = linear_interpolate(
        batch.times, batch.factor_states, vol_expiries, axis=1
    ).values  # (V, P, K)
    xi0_vq = model.forward_variance(s_grid)  # (V, Q)
    kappa_h = jnp.sqrt(2.0 * model.hurst) * jsp.gamma(model.hurst + 0.5)
    scaled_weights = kappa_h * lift.weights
    decay_qk = jnp.exp(-tau[:, None] * lift.mean_reversions[None, :])
    cond_mean = ein.contract("vpk,qk,k->vqp", y_at_t, decay_qk, scaled_weights)
    var_s = (kappa_h**2) * lift.kernel_l2_variance(s_grid)
    var_tau = (kappa_h**2) * lift.kernel_l2_variance(tau)
    cond_var_diff = jnp.maximum(var_s - var_tau[None, :], 0.0)
    eta = model.volatility_of_variance
    expected_v = xi0_vq[:, :, None] * jnp.exp(
        eta * cond_mean - 0.5 * (eta**2) * cond_var_diff[:, :, None]
    )
    vix_sq = ein.contract("q,vqp->vp", w, expected_v)
    return jnp.sqrt(jnp.maximum(vix_sq, 1.0e-16))


def _vol_index_lsmc_projection(
    batch: RoughPathBatch,
    vol_expiries: Array,
    window: Array,
    *,
    has_constant_feature: bool,
) -> tuple[Array, Array]:
    """F_T-measurable least-squares projection of forward integrated variance."""
    if batch.factor_states is None:
        raise ValueError("Simulated path batch must expose factor_states.")
    rule = legendre_rule_data(_DEFAULT_VIX_QUADRATURE_NODES)
    u = 0.5 * (rule.nodes + 1.0)
    w = 0.5 * rule.weights
    s_grid = vol_expiries[:, None] + window * u[None, :]  # (V, Q)
    var_s = linear_interpolate(batch.times, batch.variance_paths, s_grid, axis=1).values
    fwd_var = ein.contract("q,vqp->vp", w, var_s)  # (V, P)

    feat_t = linear_interpolate(
        batch.times, batch.factor_states, vol_expiries, axis=1
    ).values  # (V, P, F)
    var_t = linear_interpolate(
        batch.times, batch.variance_paths, vol_expiries, axis=1
    ).values  # (V, P)

    def _project_one(
        features: Array, v_curr: Array, target: Array
    ) -> tuple[Array, Array]:
        n_paths = target.shape[0]
        if has_constant_feature:
            design = jnp.concatenate((features, v_curr[:, None]), axis=1)
        else:
            ones = jnp.ones((n_paths, 1), dtype=jnp.float64)
            design = jnp.concatenate((ones, features, v_curr[:, None]), axis=1)
        n_basis = design.shape[1]
        denom = jnp.asarray(n_paths, dtype=jnp.float64)
        gram = ein.contract("pi,pj->ij", design, design) / denom
        ridge = jnp.ones((n_basis,), dtype=jnp.float64).at[0].set(0.0) * _LSMC_RIDGE
        gram_reg = gram + jnp.diag(ridge)
        rhs = ein.contract("pi,p->i", design, target) / denom
        solved = solve_linear(LinearSystem(DenseLinearOperator(gram_reg)), rhs)
        coeffs = solved.value
        projected = ein.contract("pi,i->p", design, coeffs)
        vix_sq = _smooth_positive_floor(projected, 1.0e-8, 1.0e-6)
        ok = solved.successful & jnp.all(jnp.isfinite(coeffs))
        return jnp.sqrt(vix_sq), ok

    vix_paths, solved_flags = jax.vmap(_project_one)(feat_t, var_t, fwd_var)
    return vix_paths, jnp.all(solved_flags)


def _vol_index_cubature(
    model: SignatureVolatilityModel,
    cubature: WienerCubaturePathData,
    vol_expiries: Array,
    window: Array,
) -> Array:
    """F_T-measurable conditional cubature VIX_T = sqrt((1/Delta) E[int sigma_s^2 ds | F_T])."""
    d = model.noise_dimension
    num_paths = cubature.path_count
    cum_frac = jnp.cumsum(cubature.segment_widths)
    dw_scan_unit = jnp.swapaxes(cubature.increments[:, :, :d], 0, 1)  # (M, P, d)
    weights = cubature.weights
    rule = legendre_rule_data(_DEFAULT_VIX_QUADRATURE_NODES)
    u_quad = 0.5 * (rule.nodes + 1.0)
    w_quad = 0.5 * rule.weights
    s_nodes = window * u_quad  # (Q,)

    def _for_one_expiry(expiry: Array) -> Array:
        init_state = model.cell.initial_state((num_paths,), dtype=jnp.float64)
        origin = jnp.zeros((num_paths, d + 1), dtype=jnp.float64)
        init_state, _ = model.cell.step(init_state, origin)
        init_w = jnp.zeros((num_paths, d), dtype=jnp.float64)

        def _outer_step(
            carry: tuple[SignatureRecurrentState, Array],
            step_inputs: tuple[Array, Array],
        ) -> tuple[tuple[SignatureRecurrentState, Array], None]:
            sig_state, w_pos = carry
            t_next, dw_k = step_inputs
            w_next = w_pos + dw_k
            t_col = jnp.full((num_paths, 1), t_next, dtype=jnp.float64)
            sig_next, _ = model.cell.step(
                sig_state, jnp.concatenate((t_col, w_next), axis=-1)
            )
            return (sig_next, w_next), None

        (state_t, w_t), _ = jax.lax.scan(
            _outer_step,
            (init_state, init_w),
            (expiry * cum_frac, jnp.sqrt(expiry) * dw_scan_unit),
        )
        state_t_2d = jax.tree.map(
            lambda leaf: jnp.broadcast_to(
                leaf[:, None, ...], (num_paths, num_paths) + leaf.shape[1:]
            ),
            state_t,
        )
        w_t_2d = jnp.broadcast_to(w_t[:, None, :], (num_paths, num_paths, d))

        def _expected_var_at_lag(lag: Array) -> Array:
            def _inner_step(
                carry: tuple[SignatureRecurrentState, Array],
                step_inputs: tuple[Array, Array],
            ) -> tuple[tuple[SignatureRecurrentState, Array], Array]:
                sig_state, w_pos = carry
                t_next, dw_k = step_inputs
                w_next = w_pos + dw_k[None, :, :]
                t_col = jnp.full((num_paths, num_paths, 1), t_next, dtype=jnp.float64)
                sig_next, feat_next = model.cell.step(
                    sig_state, jnp.concatenate((t_col, w_next), axis=-1)
                )
                return (sig_next, w_next), feat_next

            _, feat_seq = jax.lax.scan(
                _inner_step,
                (state_t_2d, w_t_2d),
                (expiry + lag * cum_frac, jnp.sqrt(lag) * dw_scan_unit),
            )
            sigma_end = model.volatility_from_signature(feat_seq[-1])
            return ein.contract("pq,q->p", sigma_end**2, weights)

        cond_var_qp = jax.vmap(_expected_var_at_lag)(s_nodes)
        vix_sq_p = ein.contract("q,qp->p", w_quad, cond_var_qp)
        return jnp.sqrt(jnp.maximum(vix_sq_p, 1.0e-16))

    return jax.vmap(_for_one_expiry)(vol_expiries)


def _price_vol_index_instruments(
    vix_paths: Array,
    vf_to_v: Array,
    vo_to_v: Array,
    vo_expiries: Array,
    vo_strikes: Array,
    vo_is_call: Array,
    rate: Array,
    weights: Array | None = None,
) -> tuple[Array, Array]:
    """Evaluate volatility-index futures and options from VIX_T path values."""
    vf_vix = vix_paths[vf_to_v]
    if weights is None:
        futures = jnp.mean(vf_vix, axis=1)
    else:
        futures = ein.contract("vp,p->v", vf_vix, weights)

    if vo_expiries.size == 0:
        return futures, jnp.empty((0,), dtype=jnp.float64)
    vo_vix = vix_paths[vo_to_v]
    sign = jnp.where(vo_is_call, 1.0, -1.0)[:, None]
    payoffs = jnp.maximum(sign * (vo_vix - vo_strikes[:, None]), 0.0)
    discount = jnp.exp(-rate * vo_expiries)
    if weights is None:
        options = discount * jnp.mean(payoffs, axis=1)
    else:
        options = discount * ein.contract("op,p->o", payoffs, weights)
    return futures, options


def _compute_atm_skew_diagnostics(
    unique_expiries: Array,
    spot: Array,
    rate: Array,
    dividend: Array,
    adjusted_spots: Array | None,
    cub_eval: SignatureCubatureEvaluation | None,
    sig_model: SignatureVolatilityModel | None,
    weights: Array | None,
) -> tuple[Array, Array, Array]:
    """Compute centered ATM implied-vol skew and short-dated power-law exponent."""
    dk = _DEFAULT_ATM_SKEW_SHIFT
    forwards = spot * jnp.exp((rate - dividend) * unique_expiries)
    k_lo = forwards * jnp.exp(-dk)
    k_hi = forwards * jnp.exp(dk)
    strikes = jnp.concatenate((k_lo, k_hi))
    expiries = jnp.concatenate((unique_expiries, unique_expiries))
    idx_to_e = jnp.concatenate(
        (
            jnp.arange(unique_expiries.size, dtype=jnp.int32),
            jnp.arange(unique_expiries.size, dtype=jnp.int32),
        )
    )
    calls_flag = jnp.ones((strikes.size,), dtype=jnp.bool_)

    if (
        cub_eval is not None
        and sig_model is not None
        and not cub_eval.includes_orthogonal_driver
    ):
        call_prices = _price_romano_touzi_cubature(
            cub_eval,
            sig_model,
            unique_expiries,
            idx_to_e,
            spot,
            strikes,
            expiries,
            rate,
            dividend,
            calls_flag,
        )
    elif adjusted_spots is not None:
        call_prices = _price_index_options_from_spots(
            adjusted_spots,
            idx_to_e,
            strikes,
            expiries,
            rate,
            calls_flag,
            weights=weights,
        )
    else:
        raise ValueError("ATM skew diagnostics require simulated or cubature spots.")

    iv = invert_black_scholes_implied_volatility(
        call_prices,
        spot,
        strikes,
        expiries,
        rate,
        dividend_yield=dividend,
        option_type=OptionType.CALL,
    ).volatility
    n_exp = unique_expiries.size
    skews = (iv[n_exp:] - iv[:n_exp]) / (2.0 * dk)
    if n_exp < 2:
        exponent = jnp.asarray(jnp.nan, dtype=jnp.float64)
    else:
        abs_skews = jnp.abs(skews)
        valid = jnp.all(abs_skews > 1.0e-12)
        log_t = jnp.log(unique_expiries)
        log_s = jnp.log(jnp.maximum(abs_skews, 1.0e-12))
        t_centered = log_t - jnp.mean(log_t)
        s_centered = log_s - jnp.mean(log_s)
        slope = jnp.sum(t_centered * s_centered) / jnp.maximum(
            jnp.sum(t_centered**2), jnp.finfo(jnp.float64).tiny
        )
        exponent = jnp.where(valid, slope, jnp.nan)
    return unique_expiries, skews, exponent


@final
class _StripEvaluationContext(StrictModule):
    """Prepared quote-strip geometry and expiry-aligned simulation grid."""

    spot: Array
    rate: Array
    dividend: Array
    unique_idx_expiries: Array
    idx_to_e: Array
    index_expiries: Array
    index_strikes: Array
    index_is_call: Array
    unique_vol_expiries: Array
    vf_to_v: Array
    vo_to_v: Array
    vo_expiries: Array
    vo_strikes: Array
    vo_is_call: Array
    window: Array
    horizon_total: Array
    sim_times: Array
    num_paths: int = eqx.field(static=True)
    num_steps: int = eqx.field(static=True)
    num_soe_factors: int = eqx.field(static=True)
    substeps_per_segment: int = eqx.field(static=True)


@final
class _StripEvaluationOutput(StrictModule):
    """Internal output bundle for one forward strip evaluation."""

    index_prices: Array
    vol_futures: Array
    vol_options: Array
    lift: MarkovianRoughLift | None
    vix_ok: Array
    skew_expiries: Array | None
    skews: Array | None
    skew_exponent: Array | None


def _build_strip_context(
    spot: Array,
    rate: Array,
    dividend: Array,
    index_strip: tuple[Array, Array, Array],
    vol_strip: tuple[Array, Array, Array, Array, Array],
    *,
    num_paths: int,
    num_steps: int,
    num_soe_factors: int,
    substeps_per_segment: int,
) -> _StripEvaluationContext:
    idx_exp, idx_k, idx_call = index_strip
    vf_exp, vo_exp, vo_k, vo_call, window = vol_strip
    unique_idx_exp, idx_to_e = _group_unique_times(idx_exp)
    all_vol_exp = jnp.concatenate((vf_exp, vo_exp))
    unique_vol_exp, vol_inv = _group_unique_times(all_vol_exp)
    vf_to_v = vol_inv[: vf_exp.size]
    vo_to_v = vol_inv[vf_exp.size :]
    horizon_total = jnp.maximum(jnp.max(unique_idx_exp), jnp.max(unique_vol_exp) + window)
    sim_times = _build_simulation_times(
        unique_idx_exp, unique_vol_exp, window, horizon_total, num_steps
    )
    return _StripEvaluationContext(
        spot=spot,
        rate=rate,
        dividend=dividend,
        unique_idx_expiries=unique_idx_exp,
        idx_to_e=idx_to_e,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_is_call=idx_call,
        unique_vol_expiries=unique_vol_exp,
        vf_to_v=vf_to_v,
        vo_to_v=vo_to_v,
        vo_expiries=vo_exp,
        vo_strikes=vo_k,
        vo_is_call=vo_call,
        window=window,
        horizon_total=horizon_total,
        sim_times=sim_times,
        num_paths=num_paths,
        num_steps=num_steps,
        num_soe_factors=num_soe_factors,
        substeps_per_segment=substeps_per_segment,
    )


def _evaluate_rough_bergomi_strip(
    model: RoughBergomiModel,
    ctx: _StripEvaluationContext,
    key: PRNGKey | None,
    lift: MarkovianRoughLift | None,
    compute_lift_diagnostics: bool,
) -> tuple[Array, Array, Array, MarkovianRoughLift, Array]:
    if key is None:
        raise ValueError("RoughBergomiModel evaluation requires a PRNGKey.")
    used_lift = (
        _bernstein_rough_lift(
            model.hurst,
            ctx.horizon_total,
            ctx.num_soe_factors,
            compute_error_diagnostics=compute_lift_diagnostics,
        )
        if lift is None
        else lift
    )
    batch = simulate_rough_bergomi_paths(
        model,
        spot=ctx.spot,
        rate=ctx.rate,
        dividend_yield=ctx.dividend,
        horizon=ctx.horizon_total,
        num_steps=ctx.num_steps,
        num_paths=ctx.num_paths,
        key=key,
        lift=used_lift,
        method="soe",
        times=ctx.sim_times,
    )
    log_spots = linear_interpolate(
        batch.times, jnp.log(batch.spot_paths), ctx.unique_idx_expiries, axis=1
    ).values
    adjusted_spots = _martingale_adjusted_spots(
        jnp.exp(log_spots), ctx.spot, ctx.rate, ctx.dividend, ctx.unique_idx_expiries
    )
    index_prices = _price_index_options_from_spots(
        adjusted_spots,
        ctx.idx_to_e,
        ctx.index_strikes,
        ctx.index_expiries,
        ctx.rate,
        ctx.index_is_call,
    )
    vix_paths = _vol_index_rough_bergomi(
        model, used_lift, batch, ctx.unique_vol_expiries, ctx.window
    )
    return (
        index_prices,
        vix_paths,
        adjusted_spots,
        used_lift,
        jnp.asarray(True, dtype=jnp.bool_),
    )


def _evaluate_signature_vol_strip(
    model: SignatureVolatilityModel,
    ctx: _StripEvaluationContext,
    key: PRNGKey | None,
    cubature: WienerCubaturePathData | None,
) -> tuple[
    Array,
    Array,
    Array | None,
    SignatureCubatureEvaluation | None,
    Array | None,
    Array,
]:
    if cubature is not None:
        cub_eval = evaluate_signature_volatility_cubature(
            model,
            spot=ctx.spot,
            rate=ctx.rate,
            dividend_yield=ctx.dividend,
            horizon=ctx.horizon_total,
            cubature=cubature,
            substeps_per_segment=ctx.substeps_per_segment,
        )
        weights = cub_eval.weights
        adjusted_spots: Array | None = None
        if cub_eval.includes_orthogonal_driver:
            log_spots = linear_interpolate(
                cub_eval.times,
                jnp.log(cub_eval.spot_paths),
                ctx.unique_idx_expiries,
                axis=1,
            ).values
            adjusted_spots = _martingale_adjusted_spots(
                jnp.exp(log_spots),
                ctx.spot,
                ctx.rate,
                ctx.dividend,
                ctx.unique_idx_expiries,
                weights=weights,
            )
            index_prices = _price_index_options_from_spots(
                adjusted_spots,
                ctx.idx_to_e,
                ctx.index_strikes,
                ctx.index_expiries,
                ctx.rate,
                ctx.index_is_call,
                weights=weights,
            )
        else:
            index_prices = _price_romano_touzi_cubature(
                cub_eval,
                model,
                ctx.unique_idx_expiries,
                ctx.idx_to_e,
                ctx.spot,
                ctx.index_strikes,
                ctx.index_expiries,
                ctx.rate,
                ctx.dividend,
                ctx.index_is_call,
            )
        vix_paths = _vol_index_cubature(
            model, cubature, ctx.unique_vol_expiries, ctx.window
        )
        return (
            index_prices,
            vix_paths,
            adjusted_spots,
            cub_eval,
            weights,
            jnp.asarray(True, dtype=jnp.bool_),
        )

    if key is None:
        raise ValueError("SignatureVolatilityModel MC evaluation requires a PRNGKey.")
    batch = simulate_signature_volatility_paths(
        model,
        spot=ctx.spot,
        rate=ctx.rate,
        dividend_yield=ctx.dividend,
        horizon=ctx.horizon_total,
        num_steps=ctx.num_steps,
        num_paths=ctx.num_paths,
        key=key,
        times=ctx.sim_times,
    )
    log_spots = linear_interpolate(
        batch.times, jnp.log(batch.spot_paths), ctx.unique_idx_expiries, axis=1
    ).values
    adjusted_spots = _martingale_adjusted_spots(
        jnp.exp(log_spots), ctx.spot, ctx.rate, ctx.dividend, ctx.unique_idx_expiries
    )
    index_prices = _price_index_options_from_spots(
        adjusted_spots,
        ctx.idx_to_e,
        ctx.index_strikes,
        ctx.index_expiries,
        ctx.rate,
        ctx.index_is_call,
    )
    vix_paths, vix_ok = _vol_index_lsmc_projection(
        batch, ctx.unique_vol_expiries, ctx.window, has_constant_feature=True
    )
    return index_prices, vix_paths, adjusted_spots, None, None, vix_ok


def _evaluate_pdv_strip(
    model: PathDependentVolatilityModel,
    ctx: _StripEvaluationContext,
    key: PRNGKey | None,
) -> tuple[Array, Array, Array, Array]:
    if key is None:
        raise ValueError("PathDependentVolatilityModel evaluation requires a PRNGKey.")
    batch = simulate_pdv_paths(
        model,
        spot=ctx.spot,
        rate=ctx.rate,
        dividend_yield=ctx.dividend,
        horizon=ctx.horizon_total,
        num_steps=ctx.num_steps,
        num_paths=ctx.num_paths,
        key=key,
        times=ctx.sim_times,
    )
    log_spots = linear_interpolate(
        batch.times, jnp.log(batch.spot_paths), ctx.unique_idx_expiries, axis=1
    ).values
    adjusted_spots = _martingale_adjusted_spots(
        jnp.exp(log_spots), ctx.spot, ctx.rate, ctx.dividend, ctx.unique_idx_expiries
    )
    index_prices = _price_index_options_from_spots(
        adjusted_spots,
        ctx.idx_to_e,
        ctx.index_strikes,
        ctx.index_expiries,
        ctx.rate,
        ctx.index_is_call,
    )
    vix_paths, vix_ok = _vol_index_lsmc_projection(
        batch, ctx.unique_vol_expiries, ctx.window, has_constant_feature=False
    )
    return index_prices, vix_paths, adjusted_spots, vix_ok


def _evaluate_model_strip_core(
    model: JointVolModel,
    ctx: _StripEvaluationContext,
    *,
    key: PRNGKey | None,
    cubature: WienerCubaturePathData | None,
    lift: MarkovianRoughLift | None,
    compute_diagnostics: bool,
) -> _StripEvaluationOutput:
    """Simulate/evaluate one model and return index prices, VIX futures, VIX options."""
    used_lift: MarkovianRoughLift | None = None
    adjusted_spots: Array | None = None
    cub_eval: SignatureCubatureEvaluation | None = None
    sig_model: SignatureVolatilityModel | None = None
    weights: Array | None = None

    if isinstance(model, RoughBergomiModel):
        index_prices, vix_paths, adjusted_spots, used_lift, vix_ok = (
            _evaluate_rough_bergomi_strip(model, ctx, key, lift, compute_diagnostics)
        )
    elif isinstance(model, SignatureVolatilityModel):
        sig_model = model
        index_prices, vix_paths, adjusted_spots, cub_eval, weights, vix_ok = (
            _evaluate_signature_vol_strip(model, ctx, key, cubature)
        )
    else:
        index_prices, vix_paths, adjusted_spots, vix_ok = _evaluate_pdv_strip(
            model, ctx, key
        )

    vol_futures, vol_options = _price_vol_index_instruments(
        vix_paths,
        ctx.vf_to_v,
        ctx.vo_to_v,
        ctx.vo_expiries,
        ctx.vo_strikes,
        ctx.vo_is_call,
        ctx.rate,
        weights=weights,
    )
    if not compute_diagnostics:
        return _StripEvaluationOutput(
            index_prices=index_prices,
            vol_futures=vol_futures,
            vol_options=vol_options,
            lift=used_lift,
            vix_ok=vix_ok,
            skew_expiries=None,
            skews=None,
            skew_exponent=None,
        )
    skew_exp, skews, exponent = _compute_atm_skew_diagnostics(
        ctx.unique_idx_expiries,
        ctx.spot,
        ctx.rate,
        ctx.dividend,
        adjusted_spots,
        cub_eval,
        sig_model,
        weights,
    )
    return _StripEvaluationOutput(
        index_prices=index_prices,
        vol_futures=vol_futures,
        vol_options=vol_options,
        lift=used_lift,
        vix_ok=vix_ok,
        skew_expiries=skew_exp,
        skews=skews,
        skew_exponent=exponent,
    )


def _pack_rough_bergomi(model: RoughBergomiModel) -> Array:
    h_frac = (model.hurst - 0.02) / 0.46
    u_h = _inverse_sigmoid(h_frac)
    u_eta = jnp.log(jnp.maximum(model.volatility_of_variance, 1.0e-4))
    u_rho = jnp.arctanh(jnp.clip(model.correlation / 0.99, -0.9999, 0.9999))
    u_xi = jnp.log(jnp.maximum(model.forward_variance_values, 1.0e-6))
    return jnp.concatenate((jnp.stack((u_h, u_eta, u_rho)), u_xi))


def _unpack_rough_bergomi(raw: Array, template: RoughBergomiModel) -> RoughBergomiModel:
    hurst = 0.02 + 0.46 * jax.nn.sigmoid(raw[0])
    eta = jnp.exp(jnp.clip(raw[1], -8.0, 3.0))
    rho = 0.99 * jnp.tanh(raw[2])
    xi_values = jnp.exp(jnp.clip(raw[3:], -12.0, 3.0))
    return RoughBergomiModel(hurst, eta, rho, template.forward_variance_times, xi_values)


def _pack_signature_vol(model: SignatureVolatilityModel) -> Array:
    u_rho = jnp.arctanh(jnp.clip(model.correlation / 0.99, -0.9999, 0.9999))
    return jnp.concatenate((model.signature_weights, u_rho[None]))


def _unpack_signature_vol(
    raw: Array, template: SignatureVolatilityModel
) -> SignatureVolatilityModel:
    weights = raw[:-1]
    rho = 0.99 * jnp.tanh(raw[-1])
    return SignatureVolatilityModel(
        weights,
        depth=template.depth,
        noise_dimension=template.noise_dimension,
        correlation=rho,
        volatility_floor=template.volatility_floor,
        floor_smoothness=template.floor_smoothness,
    )


def _pack_pdv(model: PathDependentVolatilityModel) -> Array:
    u0 = jnp.log(jnp.maximum(model.beta_0, 1.0e-5))
    u1 = model.beta_1
    u2 = _inverse_softplus(jnp.maximum(model.beta_2, 1.0e-6))
    return jnp.stack((u0, u1, u2))


def _unpack_pdv(
    raw: Array, template: PathDependentVolatilityModel
) -> PathDependentVolatilityModel:
    beta_0 = jnp.exp(jnp.clip(raw[0], -8.0, 2.0))
    beta_1 = raw[1]
    beta_2 = jax.nn.softplus(raw[2])
    return PathDependentVolatilityModel(
        beta_0,
        beta_1,
        beta_2,
        return_decays=template.return_decays,
        return_mix=template.return_mix,
        squared_decays=template.squared_decays,
        squared_mix=template.squared_mix,
        initial_return_factors=template.initial_return_factors,
        initial_squared_factors=template.initial_squared_factors,
        volatility_floor=template.volatility_floor,
        floor_smoothness=template.floor_smoothness,
    )


def _validate_model_matches_plan(
    plan: JointIndexVolatilityCalibrationPlan,
    initial_model: JointVolModel,
) -> tuple[Array, Callable[[Array], JointVolModel]]:
    match plan.model_kind:
        case "rough_bergomi":
            if not isinstance(initial_model, RoughBergomiModel):
                raise TypeError(
                    "plan.model_kind='rough_bergomi' requires a RoughBergomiModel."
                )
            return (
                _pack_rough_bergomi(initial_model),
                lambda raw: _unpack_rough_bergomi(raw, initial_model),
            )
        case "signature_vol":
            if not isinstance(initial_model, SignatureVolatilityModel):
                raise TypeError(
                    "plan.model_kind='signature_vol' requires a SignatureVolatilityModel."
                )
            if initial_model.depth != plan.signature_depth:
                raise ValueError(
                    f"initial_model.depth ({initial_model.depth}) must match "
                    f"plan.signature_depth ({plan.signature_depth})."
                )
            return (
                _pack_signature_vol(initial_model),
                lambda raw: _unpack_signature_vol(raw, initial_model),
            )
        case "pdv":
            if not isinstance(initial_model, PathDependentVolatilityModel):
                raise TypeError(
                    "plan.model_kind='pdv' requires a PathDependentVolatilityModel."
                )
            return (
                _pack_pdv(initial_model),
                lambda raw: _unpack_pdv(raw, initial_model),
            )
        case _:
            assert_never(plan.model_kind)


@checked
def evaluate_joint_index_vol_model(
    model: JointVolModel,
    *,
    spot: ArrayLike,
    rate: ArrayLike,
    index_expiries: ConvertibleToArray,
    index_strikes: ConvertibleToArray,
    vol_index_future_expiries: ConvertibleToArray,
    vol_index_option_expiries: ConvertibleToArray = (),
    vol_index_option_strikes: ConvertibleToArray = (),
    vol_index_window: ArrayLike = _DEFAULT_VOL_INDEX_WINDOW,
    dividend_yield: ArrayLike = 0.0,
    index_is_call: ConvertibleToArray | None = None,
    vol_index_option_is_call: ConvertibleToArray | None = None,
    num_paths: int = 1024,
    num_steps: int = 48,
    num_soe_factors: int = _DEFAULT_BERNSTEIN_FACTORS,
    key: PRNGKey | None = None,
    cubature: WienerCubaturePathData | None = None,
    substeps_per_segment: int = 4,
    lift: MarkovianRoughLift | None = None,
) -> JointIndexVolatilityEvaluation:
    """Evaluate synthetic index options and volatility-index futures/options jointly."""
    spot_ = _scalar_float(spot, "spot", positive=True)
    rate_ = _scalar_float(rate, "rate")
    dividend_ = _scalar_float(dividend_yield, "dividend_yield")
    window_ = _scalar_float(vol_index_window, "vol_index_window", positive=True)
    idx_exp = _vector_float(index_expiries, "index_expiries", min_size=1, positive=True)
    idx_k = _vector_float(
        index_strikes, "index_strikes", expected_size=idx_exp.size, positive=True
    )
    idx_call = _bool_vector(index_is_call, idx_exp.size, "index_is_call")
    vf_exp = _vector_float(
        vol_index_future_expiries, "vol_index_future_expiries", min_size=1, positive=True
    )
    vo_exp = _vector_float(
        vol_index_option_expiries, "vol_index_option_expiries", min_size=0, positive=True
    )
    vo_k = _vector_float(
        vol_index_option_strikes,
        "vol_index_option_strikes",
        min_size=0,
        expected_size=vo_exp.size,
        positive=True,
    )
    vo_call = _bool_vector(
        vol_index_option_is_call, vo_exp.size, "vol_index_option_is_call"
    )

    ctx = _build_strip_context(
        spot_,
        rate_,
        dividend_,
        (idx_exp, idx_k, idx_call),
        (vf_exp, vo_exp, vo_k, vo_call, window_),
        num_paths=_positive_int(num_paths, "num_paths", minimum=16),
        num_steps=_positive_int(num_steps, "num_steps", minimum=8),
        num_soe_factors=_positive_int(num_soe_factors, "num_soe_factors", minimum=4),
        substeps_per_segment=_positive_int(substeps_per_segment, "substeps_per_segment"),
    )
    out = _evaluate_model_strip_core(
        model,
        ctx,
        key=key,
        cubature=cubature,
        lift=lift,
        compute_diagnostics=True,
    )
    vol_futures = eqx.error_if(
        out.vol_futures,
        ~out.vix_ok,
        "VIX least-squares projection linear solve failed to converge.",
    )
    call_equiv = _call_prices_from_mixed(
        out.index_prices, spot_, idx_k, idx_exp, rate_, dividend_, idx_call
    )
    index_ivs = invert_black_scholes_implied_volatility(
        call_equiv,
        spot_,
        idx_k,
        idx_exp,
        rate_,
        dividend_yield=dividend_,
        option_type=OptionType.CALL,
    ).volatility
    if out.skew_expiries is None or out.skews is None or out.skew_exponent is None:
        raise RuntimeError("ATM skew diagnostics were unexpectedly omitted.")
    return JointIndexVolatilityEvaluation(
        index_prices=out.index_prices,
        index_implied_volatilities=index_ivs,
        vol_index_futures=vol_futures,
        vol_index_option_prices=out.vol_options,
        atm_skew_expiries=out.skew_expiries,
        atm_skews=out.skews,
        atm_skew_power_law_exponent=out.skew_exponent,
        lift=out.lift,
        candidate_only=True,
        live_trading=False,
    )


def _resolve_signature_cubature(
    plan: JointIndexVolatilityCalibrationPlan,
    cubature: WienerCubaturePathData | None,
) -> WienerCubaturePathData | None:
    if plan.model_kind != "signature_vol":
        if cubature is not None:
            raise ValueError(
                "cubature is only supported when model_kind='signature_vol'."
            )
        return None
    match plan.signature_mode:
        case "mc":
            if cubature is not None:
                raise ValueError("cubature cannot be passed when signature_mode='mc'.")
            return None
        case "cubature":
            if cubature is None:
                raise ValueError(
                    "signature_mode='cubature' requires a WienerCubaturePathData."
                )
            return cubature
        case _:
            assert_never(plan.signature_mode)


def _assemble_joint_calibration_result(
    plan: JointIndexVolatilityCalibrationPlan,
    quotes: JointIndexVolatilityQuotes,
    ctx: _StripEvaluationContext,
    fitted_model: JointVolModel,
    fitted_raw: Array,
    final_residuals: Array,
    *,
    out: _StripEvaluationOutput,
    opt_objective: Array,
    opt_iterations: Array,
    opt_status: Array,
    opt_converged: Array,
    evidence_binding: FinanceEvidenceBinding | None,
) -> JointIndexVolatilityCalibrationResult:
    if out.skew_expiries is None or out.skews is None or out.skew_exponent is None:
        raise RuntimeError("ATM skew diagnostics were unexpectedly omitted.")
    call_equiv = _call_prices_from_mixed(
        out.index_prices,
        quotes.spot,
        quotes.index_strikes,
        quotes.index_expiries,
        quotes.rate,
        quotes.dividend_yield,
        quotes.index_is_call,
    )
    fitted_idx_ivs = invert_black_scholes_implied_volatility(
        call_equiv,
        quotes.spot,
        quotes.index_strikes,
        quotes.index_expiries,
        quotes.rate,
        dividend_yield=quotes.dividend_yield,
        option_type=OptionType.CALL,
    ).volatility
    fitted_obs = quotes.as_observation_set(fitted_idx_ivs)
    arbitrage = evaluate_observation_arbitrage(
        fitted_obs, quotes.spot, quotes.rate, dividend_yield=quotes.dividend_yield
    )
    if plan.fail_on_arbitrage:
        fitted_raw = eqx.error_if(
            fitted_raw,
            ~arbitrage.valid,
            "calibrated joint index-volatility surface violates static no-arbitrage.",
        )
    idx_rmse = jnp.sqrt(
        jnp.mean((fitted_idx_ivs - quotes.index_implied_volatilities) ** 2)
    )
    vf_rmse = jnp.sqrt(jnp.mean((out.vol_futures - quotes.vol_index_futures) ** 2))
    vo_rmse = (
        jnp.sqrt(jnp.mean((out.vol_options - quotes.vol_index_option_prices) ** 2))
        if quotes.vol_option_count > 0
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    finite = (
        jnp.all(jnp.isfinite(fitted_raw))
        & jnp.all(jnp.isfinite(fitted_idx_ivs))
        & jnp.all(jnp.isfinite(out.vol_futures))
        & jnp.all(jnp.isfinite(out.vol_options))
        & jnp.all(jnp.isfinite(final_residuals))
    )
    converged = finite & out.vix_ok & opt_converged
    status = _resolve_calibration_status(finite, converged, arbitrage.valid)
    final_lift = (
        fit_markovian_rough_lift(
            fitted_model.hurst, ctx.horizon_total, num_factors=plan.num_soe_factors
        )
        if isinstance(fitted_model, RoughBergomiModel) and out.lift is None
        else out.lift
    )
    return JointIndexVolatilityCalibrationResult(
        model=fitted_model,
        raw_parameters=fitted_raw,
        fitted_index_prices=out.index_prices,
        fitted_index_implied_volatilities=fitted_idx_ivs,
        fitted_vol_index_futures=out.vol_futures,
        fitted_vol_index_option_prices=out.vol_options,
        residuals=final_residuals,
        index_iv_rmse=idx_rmse,
        vol_index_future_rmse=vf_rmse,
        vol_index_option_rmse=vo_rmse,
        atm_skew_expiries=out.skew_expiries,
        atm_skews=out.skews,
        atm_skew_power_law_exponent=out.skew_exponent,
        arbitrage=arbitrage,
        objective=opt_objective,
        iterations=opt_iterations,
        optimizer_status=opt_status,
        converged=converged,
        lift=final_lift,
        evidence_binding=evidence_binding,
        model_kind=plan.model_kind,
        pricing_law_id=plan.pricing_law.law_id,
        plan_id=plan.plan_id,
        status=status,
        candidate_only=True,
        live_trading=False,
    )


@checked
def calibrate_joint_index_vol_surface(
    plan: JointIndexVolatilityCalibrationPlan,
    quotes: JointIndexVolatilityQuotes,
    initial_model: JointVolModel,
    /,
    *,
    key: PRNGKey,
    cubature: WienerCubaturePathData | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> JointIndexVolatilityCalibrationResult:
    """Calibrate a rough, signature, or PDV model to index and vol-index quotes."""
    initial_raw, build_model = _validate_model_matches_plan(plan, initial_model)
    resolved_cubature = _resolve_signature_cubature(plan, cubature)
    total_quotes = (
        quotes.index_quote_count + quotes.vol_future_count + quotes.vol_option_count
    )
    if total_quotes < initial_raw.size:
        raise ValueError(
            f"Joint calibration requires at least {initial_raw.size} total quotes; "
            f"got {total_quotes}."
        )

    ctx = _build_strip_context(
        quotes.spot,
        quotes.rate,
        quotes.dividend_yield,
        (quotes.index_expiries, quotes.index_strikes, quotes.index_is_call),
        (
            quotes.vol_index_future_expiries,
            quotes.vol_index_option_expiries,
            quotes.vol_index_option_strikes,
            quotes.vol_index_option_is_call,
            quotes.vol_index_window,
        ),
        num_paths=plan.num_paths,
        num_steps=plan.num_steps,
        num_soe_factors=plan.num_soe_factors,
        substeps_per_segment=plan.substeps_per_segment,
    )
    target_idx_prices, idx_vegas = _bs_price_and_vega(
        quotes.spot,
        quotes.index_strikes,
        quotes.index_expiries,
        quotes.rate,
        quotes.dividend_yield,
        quotes.index_implied_volatilities,
        quotes.index_is_call,
    )
    vega_floor = jnp.maximum(0.01 * jnp.max(idx_vegas), _MIN_VEGA_FLOOR)
    safe_vegas = jnp.maximum(idx_vegas, vega_floor)
    sqrt_idx_w = jnp.sqrt(quotes.index_weights)
    vol_scale = jnp.asarray(plan.vol_index_weight_scale, dtype=jnp.float64)
    sqrt_vf_w = jnp.sqrt(quotes.vol_index_future_weights) * vol_scale
    sqrt_vo_w = jnp.sqrt(quotes.vol_index_option_weights) * vol_scale

    def _residual(raw: Array, _unused: None) -> Array:
        model = build_model(raw)
        out = _evaluate_model_strip_core(
            model,
            ctx,
            key=key,
            cubature=resolved_cubature,
            lift=None,
            compute_diagnostics=False,
        )
        r_idx = sqrt_idx_w * (out.index_prices - target_idx_prices) / safe_vegas
        r_vf = sqrt_vf_w * (out.vol_futures - quotes.vol_index_futures)
        if quotes.vol_option_count > 0:
            r_vo = sqrt_vo_w * (out.vol_options - quotes.vol_index_option_prices)
            return jnp.concatenate((r_idx, r_vf, r_vo))
        return jnp.concatenate((r_idx, r_vf))

    opt = least_squares(
        _residual,
        initial_raw,
        method=LevenbergMarquardt(initial_damping=plan.initial_damping),
        termination=OptimizationTermination(
            absolute_optimality=plan.tolerance,
            relative_optimality=plan.tolerance,
            absolute_step=1.0e-12,
            relative_step=1.0e-12,
            maximum_steps=plan.maximum_steps,
        ),
    )
    fitted_raw = opt.parameters
    fitted_model = build_model(fitted_raw)
    final_out = _evaluate_model_strip_core(
        fitted_model,
        ctx,
        key=key,
        cubature=resolved_cubature,
        lift=None,
        compute_diagnostics=True,
    )
    r_idx = sqrt_idx_w * (final_out.index_prices - target_idx_prices) / safe_vegas
    r_vf = sqrt_vf_w * (final_out.vol_futures - quotes.vol_index_futures)
    if quotes.vol_option_count > 0:
        r_vo = sqrt_vo_w * (final_out.vol_options - quotes.vol_index_option_prices)
        final_residuals = jnp.concatenate((r_idx, r_vf, r_vo))
    else:
        final_residuals = jnp.concatenate((r_idx, r_vf))
    opt_converged = opt.successful | (
        opt.diagnostics.final_optimality_norm <= 10.0 * plan.tolerance
    )
    return _assemble_joint_calibration_result(
        plan,
        quotes,
        ctx,
        fitted_model,
        fitted_raw,
        final_residuals,
        out=final_out,
        opt_objective=opt.objective,
        opt_iterations=opt.diagnostics.iterations,
        opt_status=opt.status,
        opt_converged=opt_converged,
        evidence_binding=evidence_binding,
    )


# ---------------------------------------------------------------------------
# Part 2: Incremental Factor-Graph Surface Calibration
# ---------------------------------------------------------------------------


def _svi_slice_total_variance(raw_slice: Array, log_moneyness: Array) -> Array:
    """Evaluate raw-SVI total variance via positive minimum-variance coordinates."""
    w_min = jax.nn.softplus(raw_slice[0]) + 1.0e-10
    slope = jax.nn.softplus(raw_slice[1]) + 1.0e-10
    rho = 0.999 * jnp.tanh(raw_slice[2])
    center = raw_slice[3]
    width = jax.nn.softplus(raw_slice[4]) + 1.0e-10
    level = w_min - slope * width * jnp.sqrt(1.0 - rho**2)
    shifted = log_moneyness - center
    return level + slope * (rho * shifted + jnp.sqrt(shifted**2 + width**2))


def _svi_surface_from_raw(expiries: Array, raw_params: Array) -> SVISurface:
    slices = []
    for idx in range(expiries.size):
        w_min = jax.nn.softplus(raw_params[idx, 0]) + 1.0e-10
        slope = jax.nn.softplus(raw_params[idx, 1]) + 1.0e-10
        rho = 0.999 * jnp.tanh(raw_params[idx, 2])
        center = raw_params[idx, 3]
        width = jax.nn.softplus(raw_params[idx, 4]) + 1.0e-10
        level = w_min - slope * width * jnp.sqrt(1.0 - rho**2)
        slices.append(
            SVISlice(expiries[idx], SVIParameters(level, slope, rho, center, width))
        )
    return SVISurface(tuple(slices))


def _svi_default_initial_raw(
    slice_count: int,
    quote_entries: Array,
    quote_slice_indices: tuple[int, ...],
) -> Array:
    slice_idx_arr = jnp.asarray(quote_slice_indices, dtype=jnp.int32)
    target_w = quote_entries[:, 1]
    weights = quote_entries[:, 2]
    thetas = jnp.stack(
        tuple(
            jnp.sum(jnp.where(slice_idx_arr == idx, weights * target_w, 0.0))
            / jnp.sum(jnp.where(slice_idx_arr == idx, weights, 0.0))
            for idx in range(slice_count)
        )
    )
    raw = jnp.zeros((slice_count, 5), dtype=jnp.float64)
    raw = raw.at[:, 0].set(_inverse_softplus(0.8 * thetas))
    raw = raw.at[:, 1].set(_inverse_softplus(0.1 * thetas + 1.0e-4))
    raw = raw.at[:, 4].set(_inverse_softplus(jnp.full_like(thetas, 0.2)))
    return raw


def _make_slice_parameter_block(slice_index: int) -> ParameterBlock:
    def _extract(params: PyTree[Any]) -> Array:
        return jnp.asarray(params, dtype=jnp.float64)[slice_index]

    def _replace(params: PyTree[Any], replacement: PyTree[Any]) -> Array:
        return (
            jnp.asarray(params, dtype=jnp.float64)
            .at[slice_index]
            .set(jnp.asarray(replacement, dtype=jnp.float64))
        )

    return ParameterBlock(_extract, _replace, block_id=f"slice_{slice_index}")


def _make_quote_residual_block(
    quote_id: str,
    slice_id: str,
    slot: int,
) -> ResidualBlock:
    def _quote_residual(
        values: tuple[PyTree[Any], ...], quote_entries: ArrayLike
    ) -> Array:
        theta = jnp.asarray(values[0], dtype=jnp.float64)
        entry = jnp.asarray(quote_entries, dtype=jnp.float64)[slot]
        pred_w = _svi_slice_total_variance(theta, entry[0])
        return jnp.atleast_1d(jnp.sqrt(entry[2]) * (pred_w - entry[1]))

    return ResidualBlock(_quote_residual, (slice_id,), block_id=quote_id)


def _make_calendar_residual_block(
    lower_slice_id: str,
    upper_slice_id: str,
    calendar_grid: Array,
    calendar_weight: float,
    calendar_smoothness_weight: float,
) -> ResidualBlock:
    sqrt_barrier = jnp.sqrt(jnp.asarray(calendar_weight, dtype=jnp.float64))
    sqrt_smooth = jnp.sqrt(jnp.asarray(calendar_smoothness_weight, dtype=jnp.float64))

    def _calendar_residual(values: tuple[PyTree[Any], ...], _args: object) -> Array:
        w_lo = _svi_slice_total_variance(
            jnp.asarray(values[0], dtype=jnp.float64), calendar_grid
        )
        w_hi = _svi_slice_total_variance(
            jnp.asarray(values[1], dtype=jnp.float64), calendar_grid
        )
        barrier = sqrt_barrier * jnp.maximum(w_lo - w_hi, 0.0)
        if calendar_smoothness_weight > 0.0:
            diff = w_hi - w_lo
            smooth = sqrt_smooth * (diff - jnp.mean(diff))
            return jnp.concatenate((barrier, smooth))
        return barrier

    return ResidualBlock(
        _calendar_residual,
        (lower_slice_id, upper_slice_id),
        block_id=f"calendar_{lower_slice_id}_{upper_slice_id}",
    )


def _build_svi_factor_graph(
    slice_count: int,
    quote_ids: tuple[str, ...],
    quote_slice_indices: tuple[int, ...],
    calendar_grid: Array,
    calendar_weight: float,
    calendar_smoothness_weight: float,
    problem_id: str,
) -> ResidualGraphProblem:
    param_blocks = tuple(_make_slice_parameter_block(idx) for idx in range(slice_count))
    quote_blocks = tuple(
        _make_quote_residual_block(q_id, f"slice_{slice_idx}", slot)
        for slot, (q_id, slice_idx) in enumerate(
            zip(quote_ids, quote_slice_indices, strict=True)
        )
    )
    calendar_blocks = tuple(
        _make_calendar_residual_block(
            f"slice_{idx}",
            f"slice_{idx + 1}",
            calendar_grid,
            calendar_weight,
            calendar_smoothness_weight,
        )
        for idx in range(slice_count - 1)
    )
    return ResidualGraphProblem(
        param_blocks,
        quote_blocks + calendar_blocks,
        problem_id=problem_id,
    )


def _high_precision_lm(initial_damping: float) -> LevenbergMarquardt:
    return LevenbergMarquardt(
        initial_damping=initial_damping,
        linear_policy=LinearSolvePolicy(
            GeneralizedLSMR(),
            tolerance=TolerancePolicy(relative=1.0e-11, absolute=1.0e-13, max_steps=256),
        ),
    )


def _graph_objective_and_gradient(
    graph: ResidualGraphProblem,
    params: Array,
    quote_entries: Array,
) -> tuple[Array, Array]:
    def _obj(p: Array) -> Array:
        residuals = graph.residual(p, quote_entries)
        return 0.5 * sum(
            (jnp.sum(leaf**2) for leaf in jax.tree.leaves(residuals)),
            start=jnp.asarray(0.0, dtype=jnp.float64),
        )

    return jax.value_and_grad(_obj)(params)


def _solve_local_subgraph(
    graph: ResidualGraphProblem,
    base_params: Array,
    quote_entries: Array,
    active_indices: tuple[int, ...],
    *,
    maximum_steps: int,
    tolerance: float,
    initial_damping: float,
) -> tuple[Array, Array, Array]:
    """Warm-started LM over only active parameter blocks and incident factors."""
    active_ids = frozenset(f"slice_{idx}" for idx in active_indices)
    incident_blocks = tuple(
        block
        for block in graph.residual_blocks
        if any(pid in active_ids for pid in block.parameter_ids)
    )
    active_idx_arr = jnp.asarray(active_indices, dtype=jnp.int32)
    init_sub = base_params[active_idx_arr]

    def _scatter(sub_params: Array) -> Array:
        return base_params.at[active_idx_arr].set(sub_params)

    def _sub_residual(sub_params: Array, args: Array) -> tuple[PyTree[Array], ...]:
        full = _scatter(sub_params)
        values = graph.parameter_values(full)
        return tuple(
            block.evaluate(
                tuple(values[pid] for pid in block.parameter_ids),
                args,
            )
            for block in incident_blocks
        )

    step_tol = min(1.0e-13, 0.01 * tolerance)
    opt = least_squares(
        _sub_residual,
        init_sub,
        method=_high_precision_lm(initial_damping),
        termination=OptimizationTermination(
            absolute_optimality=tolerance,
            relative_optimality=0.0,
            absolute_step=step_tol,
            relative_step=step_tol,
            maximum_steps=maximum_steps,
        ),
        args=quote_entries,
    )
    return _scatter(opt.parameters), opt.diagnostics.iterations, opt.successful


@final
class IncrementalCalibrationState(StrictModule):
    """Persistent multi-expiry SVI factor-graph state for live incremental updates."""

    incremental_graph: IncrementalResidualGraph
    raw_parameters: Array
    surface: SVISurface
    slice_expiries: Array
    quote_entries: Array
    calendar_grid: Array
    arbitrage: SurfaceArbitrageEvidence
    evidence_binding: FinanceEvidenceBinding | None
    quote_ids: tuple[str, ...] = eqx.field(static=True)
    quote_slice_indices: tuple[int, ...] = eqx.field(static=True)
    pricing_law: PricingLaw = eqx.field(static=True)
    calendar_weight: float = eqx.field(static=True)
    calendar_smoothness_weight: float = eqx.field(static=True)
    maximum_steps: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    initial_damping: float = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)

    @property
    def slice_count(self) -> int:
        return self.slice_expiries.size

    @property
    def quote_count(self) -> int:
        return len(self.quote_ids)


@final
class IncrementalQuoteUpdateResult(StrictModule):
    """Warm-started incremental factor-graph update and affected-subgraph evidence."""

    state: IncrementalCalibrationState
    factor_update: IncrementalFactorUpdate
    surface: SVISurface
    raw_parameters: Array
    residual_norm: Array
    gradient_norm: Array
    iterations: Array
    converged: Array
    arbitrage: SurfaceArbitrageEvidence
    reoptimized_block_ids: tuple[str, ...] = eqx.field(static=True)
    pricing_law_id: str = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)


@checked
def prepare_incremental_surface_calibration(
    observations: VolatilityObservationSet,
    pricing_law: PricingLaw,
    /,
    *,
    calendar_weight: float = 10.0,
    calendar_smoothness_weight: float = 0.0,
    calendar_grid: ConvertibleToArray | None = None,
    relinearization_threshold: float = 1.0e-3,
    maximum_steps: int = 200,
    tolerance: float = 1.0e-10,
    initial_damping: float = 1.0e-3,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> IncrementalCalibrationState:
    """Compile and calibrate a multi-expiry SVI surface as an incremental factor graph."""
    cal_w = _nonnegative_float(calendar_weight, "calendar_weight")
    smooth_w = _nonnegative_float(
        calendar_smoothness_weight, "calendar_smoothness_weight"
    )
    relin_thresh = _nonnegative_float(
        relinearization_threshold, "relinearization_threshold"
    )
    max_steps = _positive_int(maximum_steps, "maximum_steps")
    tol = _positive_float(tolerance, "tolerance")
    damping = _positive_float(initial_damping, "initial_damping")

    cal_grid = (
        jnp.asarray(
            [-5.0, -2.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.5, 5.0],
            dtype=jnp.float64,
        )
        if calendar_grid is None
        else _vector_float(calendar_grid, "calendar_grid", min_size=2)
    )
    host_valid = np.asarray(observations.valid, dtype=np.bool_)
    host_exp = np.asarray(observations.expiries, dtype=np.float64)[host_valid]
    host_k = np.asarray(observations.log_moneyness, dtype=np.float64)[host_valid]
    host_w_tot = np.asarray(observations.total_variances, dtype=np.float64)[host_valid]
    host_weights = np.asarray(observations.weights, dtype=np.float64)[host_valid]
    unique_expiries, inv = np.unique(host_exp, return_inverse=True)
    if unique_expiries.size < 1:
        raise ValueError("observations must contain at least one active expiry slice.")
    if any(np.count_nonzero(inv == idx) < 5 for idx in range(unique_expiries.size)):
        raise ValueError("each active SVI expiry slice requires at least 5 quotes.")

    slice_expiries = jnp.asarray(unique_expiries, dtype=jnp.float64)
    quote_entries = jnp.asarray(
        np.stack((host_k, host_w_tot, host_weights), axis=1), dtype=jnp.float64
    )
    quote_ids = tuple(f"quote_{idx}" for idx in range(host_exp.size))
    quote_slice_indices = tuple(int(idx) for idx in inv.tolist())
    problem_id = canonical_fingerprint(
        {
            "kind": "incremental-svi-surface-graph",
            "pricing_law_id": pricing_law.law_id,
            "slice_expiries": unique_expiries.tolist(),
            "calendar_weight": cal_w,
            "calendar_smoothness_weight": smooth_w,
        }
    )
    graph = _build_svi_factor_graph(
        unique_expiries.size,
        quote_ids,
        quote_slice_indices,
        cal_grid,
        cal_w,
        smooth_w,
        problem_id,
    )
    init_raw = _svi_default_initial_raw(
        unique_expiries.size, quote_entries, quote_slice_indices
    )
    step_tol = min(1.0e-13, 0.01 * tol)
    opt = least_squares(
        graph.as_least_squares_problem(),
        init_raw,
        method=_high_precision_lm(damping),
        termination=OptimizationTermination(
            absolute_optimality=tol,
            relative_optimality=0.0,
            absolute_step=step_tol,
            relative_step=step_tol,
            maximum_steps=max_steps,
        ),
        args=quote_entries,
    )
    solved_raw = eqx.error_if(
        opt.parameters,
        (~opt.successful) | jnp.any(~jnp.isfinite(opt.parameters)),
        "Initial incremental surface calibration failed to converge.",
    )
    incremental = prepare_incremental_factor_graph(
        graph,
        solved_raw,
        args=quote_entries,
        relinearization_threshold=relin_thresh,
    )
    surface = _svi_surface_from_raw(slice_expiries, solved_raw)
    arbitrage = evaluate_surface_arbitrage(surface)
    return IncrementalCalibrationState(
        incremental_graph=incremental,
        raw_parameters=solved_raw,
        surface=surface,
        slice_expiries=slice_expiries,
        quote_entries=quote_entries,
        calendar_grid=cal_grid,
        arbitrage=arbitrage,
        evidence_binding=evidence_binding,
        quote_ids=quote_ids,
        quote_slice_indices=quote_slice_indices,
        pricing_law=pricing_law,
        calendar_weight=cal_w,
        calendar_smoothness_weight=smooth_w,
        maximum_steps=max_steps,
        tolerance=tol,
        initial_damping=damping,
        candidate_only=True,
        live_trading=False,
    )


def _resolve_existing_quote_slot(
    state: IncrementalCalibrationState,
    quote_id: str | None,
    quote_index: int | None,
) -> tuple[int, str, int]:
    if quote_id is not None and quote_index is not None:
        raise ValueError("Provide either quote_id or quote_index, not both.")
    if quote_id is not None:
        if quote_id not in state.quote_ids:
            raise ValueError(f"Unknown quote_id {quote_id!r}.")
        slot = state.quote_ids.index(quote_id)
        return slot, quote_id, state.quote_slice_indices[slot]
    if (
        quote_index is None
        or isinstance(quote_index, bool)
        or not isinstance(quote_index, int)
    ):
        raise TypeError("quote_index must be an integer.")
    if not (0 <= quote_index < state.quote_count):
        raise ValueError(
            f"quote_index {quote_index} out of range [0, {state.quote_count})."
        )
    return (
        quote_index,
        state.quote_ids[quote_index],
        state.quote_slice_indices[quote_index],
    )


def _resolve_new_quote_slice(
    state: IncrementalCalibrationState,
    expiry: ArrayLike | None,
    log_moneyness: ArrayLike | None,
) -> tuple[int, Array, Array]:
    if expiry is None or log_moneyness is None:
        raise ValueError(
            "Adding a new quote requires both expiry and log_moneyness when "
            "quote_id and quote_index are omitted."
        )
    expiry_ = _scalar_float(expiry, "expiry", positive=True)
    k_ = _scalar_float(log_moneyness, "log_moneyness")
    diffs = np.abs(np.asarray(state.slice_expiries) - float(expiry_))
    nearest = int(np.argmin(diffs))
    if diffs[nearest] > 1.0e-12 * max(1.0, float(expiry_)):
        raise ValueError(
            "New quote expiry must match an existing calibrated slice expiry."
        )
    return nearest, state.slice_expiries[nearest], k_


def _expand_and_solve_subgraph(
    graph: ResidualGraphProblem,
    base_params: Array,
    quote_entries: Array,
    seed_slice: int,
    slice_count: int,
    *,
    maximum_steps: int,
    tolerance: float,
    initial_damping: float,
) -> tuple[Array, tuple[int, ...], Array, Array]:
    """Solve affected subgraph and expand along coupled blocks only if needed."""
    active: list[int] = [seed_slice]
    total_iters = jnp.asarray(0, dtype=jnp.int32)
    current = base_params
    converged = jnp.asarray(True, dtype=jnp.bool_)
    for _ in range(slice_count):
        current, iters, ok = _solve_local_subgraph(
            graph,
            current,
            quote_entries,
            tuple(active),
            maximum_steps=maximum_steps,
            tolerance=tolerance,
            initial_damping=initial_damping,
        )
        total_iters = total_iters + iters
        converged = ok
        _, full_grad = _graph_objective_and_gradient(graph, current, quote_entries)
        block_grad_norms = np.asarray(jnp.linalg.norm(full_grad, axis=1))
        newly_active = [
            idx
            for idx in range(slice_count)
            if idx not in active and float(block_grad_norms[idx]) > 10.0 * tolerance
        ]
        if not newly_active:
            break
        active.extend(newly_active)
        active.sort()
    return current, tuple(active), total_iters, converged


@checked
def update_incremental_quote(
    state: IncrementalCalibrationState,
    /,
    *,
    implied_volatility: ArrayLike,
    quote_id: str | None = None,
    quote_index: int | None = None,
    expiry: ArrayLike | None = None,
    log_moneyness: ArrayLike | None = None,
    weight: ArrayLike | None = None,
) -> IncrementalQuoteUpdateResult:
    """Apply a quote bump or new quote via an incremental factor-graph update."""
    iv_ = _scalar_float(implied_volatility, "implied_volatility", positive=True)
    is_new_quote = quote_id is None and quote_index is None
    if is_new_quote:
        slice_idx, slice_expiry, k_val = _resolve_new_quote_slice(
            state, expiry, log_moneyness
        )
        w_val = (
            jnp.asarray(1.0, dtype=jnp.float64)
            if weight is None
            else _scalar_float(weight, "weight", positive=True)
        )
        new_slot = state.quote_count
        new_quote_id = f"quote_{new_slot}"
        new_entry = jnp.stack((k_val, (iv_**2) * slice_expiry, w_val))[None, :]
        new_quote_entries = jnp.concatenate((state.quote_entries, new_entry), axis=0)
        new_factor = _make_quote_residual_block(
            new_quote_id, f"slice_{slice_idx}", new_slot
        )
        base_graph = state.incremental_graph.prepared.graph
        active_graph = ResidualGraphProblem(
            base_graph.parameter_blocks,
            base_graph.residual_blocks + (new_factor,),
            problem_id=base_graph.problem_id,
        )
        new_quote_ids = state.quote_ids + (new_quote_id,)
        new_quote_slices = state.quote_slice_indices + (slice_idx,)
    else:
        slot, resolved_id, slice_idx = _resolve_existing_quote_slot(
            state, quote_id, quote_index
        )
        existing_entry = state.quote_entries[slot]
        w_val = (
            existing_entry[2]
            if weight is None
            else _scalar_float(weight, "weight", positive=True)
        )
        slice_expiry = state.slice_expiries[slice_idx]
        updated_entry = jnp.stack((existing_entry[0], (iv_**2) * slice_expiry, w_val))
        new_quote_entries = state.quote_entries.at[slot].set(updated_entry)
        active_graph = state.incremental_graph.prepared.graph
        new_quote_ids = state.quote_ids
        new_quote_slices = state.quote_slice_indices

    new_params, active_slices, total_iters, sub_ok = _expand_and_solve_subgraph(
        active_graph,
        state.raw_parameters,
        new_quote_entries,
        slice_idx,
        state.slice_count,
        maximum_steps=state.maximum_steps,
        tolerance=state.tolerance,
        initial_damping=state.initial_damping,
    )
    if is_new_quote:
        updated_inc, factor_update = add_incremental_factor(
            state.incremental_graph,
            new_factor,
            new_params,
            args=new_quote_entries,
        )
    else:
        updated_inc, factor_update = update_incremental_factor_graph(
            state.incremental_graph,
            active_graph,
            new_params,
            changed_factors=(resolved_id,),
            args=new_quote_entries,
        )

    obj, grad = _graph_objective_and_gradient(active_graph, new_params, new_quote_entries)
    residual_norm = jnp.sqrt(jnp.maximum(2.0 * obj, 0.0))
    gradient_norm = jnp.linalg.norm(grad)
    surface = _svi_surface_from_raw(state.slice_expiries, new_params)
    arbitrage = evaluate_surface_arbitrage(surface)
    converged = (
        sub_ok
        & jnp.all(jnp.isfinite(new_params))
        & jnp.isfinite(residual_norm)
        & jnp.isfinite(gradient_norm)
        & (gradient_norm <= 10.0 * state.tolerance)
    )
    next_state = IncrementalCalibrationState(
        incremental_graph=updated_inc,
        raw_parameters=new_params,
        surface=surface,
        slice_expiries=state.slice_expiries,
        quote_entries=new_quote_entries,
        calendar_grid=state.calendar_grid,
        arbitrage=arbitrage,
        evidence_binding=state.evidence_binding,
        quote_ids=new_quote_ids,
        quote_slice_indices=new_quote_slices,
        pricing_law=state.pricing_law,
        calendar_weight=state.calendar_weight,
        calendar_smoothness_weight=state.calendar_smoothness_weight,
        maximum_steps=state.maximum_steps,
        tolerance=state.tolerance,
        initial_damping=state.initial_damping,
        candidate_only=True,
        live_trading=False,
    )
    return IncrementalQuoteUpdateResult(
        state=next_state,
        factor_update=factor_update,
        surface=surface,
        raw_parameters=new_params,
        residual_norm=residual_norm,
        gradient_norm=gradient_norm,
        iterations=total_iters,
        converged=converged,
        arbitrage=arbitrage,
        reoptimized_block_ids=tuple(f"slice_{idx}" for idx in active_slices),
        pricing_law_id=state.pricing_law.law_id,
        candidate_only=True,
        live_trading=False,
    )


# ---------------------------------------------------------------------------
# Part 3: Implicit Function Theorem Calibration-to-Quote Greeks
# ---------------------------------------------------------------------------


@final
class CalibratedQuoteGreekResult(StrictModule):
    """Exact IFT sensitivities dV(theta*(q), q)/dq without bump-and-recalibrate."""

    valuation_value: Array
    quote_sensitivities: Array
    parameter_sensitivities: Array
    direct_quote_sensitivities: Array
    calibrated_parameters: Array
    residual_norm: Array
    stationarity_norm: Array
    jacobian_singular_values: Array
    jacobian_min_singular_value: Array
    jacobian_condition_number: Array
    converged: Array
    implicit_greek_result: GreekResult | None
    evidence_binding: FinanceEvidenceBinding | None
    route: CalibratedGreekRoute = eqx.field(static=True)
    pricing_law_id: str = eqx.field(static=True)
    valuation_id: str = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)


def _augmented_residual(
    residual_fn: Callable[[Array, Array], Array],
    init_params: Array,
    damping_reg: float,
) -> Callable[[Array, Array], Array]:
    if damping_reg == 0.0:
        return lambda theta, q: jnp.asarray(
            residual_fn(theta, q), dtype=jnp.float64
        ).reshape((-1,))
    sqrt_lam = jnp.sqrt(jnp.asarray(damping_reg, dtype=jnp.float64))

    def _reg_residual(theta: Array, q: Array) -> Array:
        base = jnp.asarray(residual_fn(theta, q), dtype=jnp.float64).reshape((-1,))
        return jnp.concatenate((base, sqrt_lam * (theta - init_params)))

    return _reg_residual


def _compute_jacobian_conditioning(
    aug_residual: Callable[[Array, Array], Array],
    theta_star: Array,
    quotes: Array,
    *,
    stationarity_hessian: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    operator = (
        jax.jacrev(aug_residual, argnums=0)(theta_star, quotes)
        if stationarity_hessian is None
        else stationarity_hessian
    )
    svd = factorize(DenseLinearOperator(operator), FactorizationPolicy("svd"))
    singular_values = svd.singular_values()
    min_sv = singular_values[-1]
    cond = jnp.where(
        min_sv > 0.0,
        singular_values[0] / jnp.where(min_sv > 0.0, min_sv, 1.0),
        jnp.inf,
    )
    full_rank = svd.rank() == theta_star.size
    return singular_values, min_sv, cond, full_rank


def _solve_calibrated_theta_stationarity(
    aug_residual: Callable[[Array, Array], Array],
    init_params: Array,
    quotes: Array,
    *,
    maximum_steps: int,
    tolerance: float,
    initial_damping: float,
) -> Array:
    lm_opt = least_squares(
        aug_residual,
        init_params,
        method=_high_precision_lm(initial_damping),
        termination=OptimizationTermination(
            absolute_optimality=max(tolerance, 1.0e-10),
            relative_optimality=0.0,
            absolute_step=1.0e-13,
            relative_step=1.0e-13,
            maximum_steps=maximum_steps,
        ),
        args=quotes,
    )
    if init_params.size > 64:
        return lm_opt.parameters
    polish = minimize(
        lambda p, q: 0.5 * jnp.sum(aug_residual(p, q) ** 2),
        lm_opt.parameters,
        method=DenseNewtonDogleg(),
        termination=OptimizationTermination(
            absolute_optimality=min(tolerance, 1.0e-13),
            relative_optimality=0.0,
            absolute_step=1.0e-15,
            relative_step=1.0e-15,
            maximum_steps=max(40, maximum_steps // 2),
        ),
        args=quotes,
    )
    return polish.parameters


@checked
def evaluate_calibrated_quote_greeks(
    residual_fn: Callable[[Array, Array], Array],
    valuation_fn: Callable[[Array, Array], Array],
    initial_parameters: ConvertibleToArray,
    quotes: ConvertibleToArray,
    pricing_law: PricingLaw,
    /,
    *,
    route: CalibratedGreekRoute = "implicit_stationarity",
    damping_regularization: float = 0.0,
    maximum_steps: int = 200,
    tolerance: float = 1.0e-11,
    initial_damping: float = 1.0e-3,
    valuation_id: str = "calibrated-quote-greeks",
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> CalibratedQuoteGreekResult:
    """Compute exact calibration-to-quote sensitivities dV(theta*(q), q)/dq via IFT."""
    resolved_route = parse(route, CalibratedGreekRoute, "route")
    if not isinstance(valuation_id, str) or not valuation_id:
        raise ValueError("valuation_id must be a non-empty string.")
    reg_ = _nonnegative_float(damping_regularization, "damping_regularization")
    max_steps = _positive_int(maximum_steps, "maximum_steps")
    tol = _positive_float(tolerance, "tolerance")
    damping = _positive_float(initial_damping, "initial_damping")

    init_params = _vector_float(initial_parameters, "initial_parameters", min_size=1)
    quotes_ = _vector_float(quotes, "quotes", min_size=1)
    aug_res = _augmented_residual(residual_fn, init_params, reg_)

    def _scalar_val(theta: Array, q: Array) -> Array:
        out = jnp.asarray(valuation_fn(theta, q), dtype=jnp.float64)
        if out.shape != ():
            raise ValueError("valuation_fn must return a scalar valuation.")
        return out

    def _stationarity(theta: Array, q: Array) -> Array:
        return jax.grad(lambda p: 0.5 * jnp.sum(aug_res(p, q) ** 2))(theta)

    implicit_result: GreekResult | None = None
    stationarity_hessian: Array | None = None
    match resolved_route:
        case "implicit_stationarity":
            theta_star = _solve_calibrated_theta_stationarity(
                aug_res,
                init_params,
                quotes_,
                maximum_steps=max_steps,
                tolerance=tol,
                initial_damping=damping,
            )
            val = _scalar_val(theta_star, quotes_)
            h_tt = jax.jacfwd(_stationarity, argnums=0)(theta_star, quotes_)
            stationarity_hessian = h_tt
            h_tq = jax.jacrev(_stationarity, argnums=1)(theta_star, quotes_)
            dv_dtheta = jax.grad(_scalar_val, argnums=0)(theta_star, quotes_)
            dv_dq_direct = jax.grad(_scalar_val, argnums=1)(theta_star, quotes_)
            request = GreekRequest(tuple(f"quote_{idx}" for idx in range(quotes_.size)))
            implicit_result = evaluate_implicit_greeks(
                h_tt,
                h_tq,
                dv_dtheta,
                dv_dq_direct,
                request,
                valuation_id=valuation_id,
                evidence_binding=evidence_binding,
            )
            total_quote_grad = implicit_result.first_order
        case "implicit_least_squares":
            lm = _high_precision_lm(damping)
            term = OptimizationTermination(
                absolute_optimality=tol,
                relative_optimality=0.0,
                absolute_step=1.0e-13,
                relative_step=1.0e-13,
                maximum_steps=max_steps,
            )
            minres_policy = LinearSolvePolicy(
                MINRES(),
                tolerance=TolerancePolicy(
                    relative=1.0e-10, absolute=1.0e-12, max_steps=512
                ),
            )

            def _composed(q: Array) -> tuple[Array, Array]:
                th = implicit_least_squares(
                    aug_res,
                    init_params,
                    method=lm,
                    termination=term,
                    args=q,
                    linear_policy=minres_policy,
                )
                th_arr = jnp.asarray(th, dtype=jnp.float64)
                return _scalar_val(th_arr, q), th_arr

            (val, theta_star), total_quote_grad = jax.value_and_grad(
                _composed, has_aux=True
            )(quotes_)
            dv_dtheta = jax.grad(_scalar_val, argnums=0)(theta_star, quotes_)
            dv_dq_direct = jax.grad(_scalar_val, argnums=1)(theta_star, quotes_)
        case _:
            assert_never(resolved_route)

    residual_vec = aug_res(theta_star, quotes_)
    residual_norm = jnp.linalg.norm(residual_vec)
    stationarity_norm = jnp.linalg.norm(_stationarity(theta_star, quotes_))
    sv, min_sv, cond, full_rank = _compute_jacobian_conditioning(
        aug_res, theta_star, quotes_, stationarity_hessian=stationarity_hessian
    )
    finite = (
        jnp.isfinite(val)
        & jnp.all(jnp.isfinite(total_quote_grad))
        & jnp.all(jnp.isfinite(dv_dtheta))
        & jnp.all(jnp.isfinite(theta_star))
        & jnp.isfinite(residual_norm)
        & jnp.isfinite(min_sv)
    )
    converged = finite & full_rank & (stationarity_norm <= max(100.0 * tol, 1.0e-7))
    return CalibratedQuoteGreekResult(
        valuation_value=val,
        quote_sensitivities=total_quote_grad,
        parameter_sensitivities=dv_dtheta,
        direct_quote_sensitivities=dv_dq_direct,
        calibrated_parameters=theta_star,
        residual_norm=residual_norm,
        stationarity_norm=stationarity_norm,
        jacobian_singular_values=sv,
        jacobian_min_singular_value=min_sv,
        jacobian_condition_number=cond,
        converged=converged,
        implicit_greek_result=implicit_result,
        evidence_binding=evidence_binding,
        route=resolved_route,
        pricing_law_id=pricing_law.law_id,
        valuation_id=valuation_id,
        candidate_only=True,
        live_trading=False,
    )


__all__ = [
    "CalibratedGreekRoute",
    "CalibratedQuoteGreekResult",
    "IncrementalCalibrationState",
    "IncrementalQuoteUpdateResult",
    "JointIndexVolatilityCalibrationPlan",
    "JointIndexVolatilityCalibrationResult",
    "JointIndexVolatilityEvaluation",
    "JointIndexVolatilityQuotes",
    "JointVolModel",
    "JointVolModelKind",
    "SignatureEvaluationMode",
    "calibrate_joint_index_vol_surface",
    "evaluate_calibrated_quote_greeks",
    "evaluate_joint_index_vol_model",
    "prepare_incremental_surface_calibration",
    "update_incremental_quote",
]
