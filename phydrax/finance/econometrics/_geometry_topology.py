#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Nonlinear RMT/QIS covariance cleaning, SPD/Grassmann geometry, topology, and PGM contagion."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    HermitianSpectrum,
)
from ...linalg.backends._jax_dense import DenseSVDState
from ...metrix._bures_wasserstein import BuresWassersteinSPDManifold
from ...metrix._matrix_manifold import AffineInvariantSPDManifold, GrassmannManifold
from ...metrix._statistics import frechet_mean, FrechetMeanResult
from ...ml._batch import MLBatch
from ...ml._contracts import FitResult
from ...ml.covariance._estimators import CovarianceModel, GraphicalLasso
from ...pgm._belief_propagation import (
    initialize_belief_propagation,
    prepare_belief_propagation,
    run_belief_propagation,
    SumProductBeliefPropagation,
    SumProductBeliefPropagationResult,
)
from ...pgm._bp_advanced import (
    AdvancedBeliefPropagationResult,
    run_implicit_belief_propagation,
)
from ...pgm._elimination import (
    junction_tree_calibrate,
    JunctionTreeResult,
    plan_junction_tree,
    plan_variable_elimination,
)
from ...pgm._model import DiscreteFactorGraph
from ...pgm._structured import ising_factor_graph, potts_factor_graph
from ...topology._advanced import PointCloudComplexPolicy, vietoris_rips_complex
from ...topology._coefficients import PrimeField
from ...topology._complex import CellSubcomplex
from ...topology._diagram import PackedPersistenceDiagram
from ...topology._diagram_distance import diagram_wasserstein_distance
from ...topology._features import (
    betti_curve,
    persistence_image,
    PersistenceFeaturePolicy,
)
from ...topology._filtration import CellFiltration
from ...topology._temporal import (
    compute_vineyard,
    compute_zigzag_topology,
    VineyardResult,
    ZigzagCellOperation,
    ZigzagTopologyResult,
)
from ...typing import checked, parse
from ...uq._covariance import DenseCovariance
from ..core import FinanceEvidenceBinding, PhysicalLaw
from ._covariance import CovarianceFit, prepare_covariance
from ._returns import ReturnResult


type SPDMetricKind = Literal["bures-wasserstein", "affine-invariant"]
type ContagionInferenceMethod = Literal[
    "junction-tree", "implicit-bp", "belief-propagation"
]


def _geometry_evidence(data_id: str, model_id: str, route: str) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "geometry-data-evidence", "data": data_id}),),
        (canonical_fingerprint({"kind": "geometry-model-evidence", "model": model_id}),),
        (canonical_fingerprint({"kind": "geometry-numerical-evidence", "route": route}),),
        (
            canonical_fingerprint(
                {"kind": "geometry-use-evidence", "trade_emission": False}
            ),
        ),
    )


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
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


# ---------------------------------------------------------------------------
# 1. Nonlinear RMT Shrinkage / Ledoit–Wolf QIS Rotational Invariant Estimator
# ---------------------------------------------------------------------------


@final
class RIECleaningDefinition(StrictModule):
    """Ledoit–Wolf Quadratic-Inverse Shrinkage (QIS/RIE) nonlinear spectral cleaning."""

    preserve_trace: bool = eqx.field(static=True)
    isotonic: bool = eqx.field(static=True)
    eigenvalue_floor: float = eqx.field(static=True)
    bandwidth_scale: float = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        preserve_trace: bool = True,
        isotonic: bool = True,
        eigenvalue_floor: float = 1.0e-10,
        bandwidth_scale: float = 1.0,
    ) -> None:
        floor = _positive_float(eigenvalue_floor, "eigenvalue_floor")
        bw_scale = _positive_float(bandwidth_scale, "bandwidth_scale")
        self.preserve_trace = bool(preserve_trace)
        self.isotonic = bool(isotonic)
        self.eigenvalue_floor = floor
        self.bandwidth_scale = bw_scale
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-rie-cleaning-definition",
                "preserve_trace": bool(preserve_trace),
                "isotonic": bool(isotonic),
                "eigenvalue_floor": floor,
                "bandwidth_scale": bw_scale,
            }
        )


@final
class RIECleaningResult(StrictModule):
    """QIS/RIE cleaned covariance with spectral, trace, and conditioning evidence."""

    covariance: DenseCovariance
    raw_eigenvalues: Array
    cleaned_eigenvalues: Array
    concentration_ratio: Array
    bandwidth: Array
    trace_before: Array
    trace_after: Array
    condition_before: Array
    condition_after: Array
    effective_rank: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


def _pava_nondecreasing(values: Array, /) -> Array:
    """Exact O(p) Pool-Adjacent-Violators isotonic regression in pure JAX."""
    n = values.shape[0]
    dtype = values.dtype
    type _State = tuple[Array, Array, Array]

    def push_step(i: Array, state: _State) -> _State:
        block_vals, block_counts, top = state
        block_vals = block_vals.at[top].set(values[i])
        block_counts = block_counts.at[top].set(jnp.int32(1))
        top = top + jnp.int32(1)

        def needs_merge(inner: _State) -> Array:
            b_vals, _, ptr = inner
            has_pair = ptr >= jnp.int32(2)
            left = jnp.maximum(ptr - jnp.int32(2), jnp.int32(0))
            right = jnp.maximum(ptr - jnp.int32(1), jnp.int32(0))
            return has_pair & (b_vals[left] > b_vals[right])

        def merge_once(inner: _State) -> _State:
            b_vals, b_counts, ptr = inner
            left = ptr - jnp.int32(2)
            right = ptr - jnp.int32(1)
            c_left = b_counts[left]
            c_right = b_counts[right]
            c_tot = c_left + c_right
            merged_val = (
                b_vals[left] * c_left.astype(dtype)
                + b_vals[right] * c_right.astype(dtype)
            ) / c_tot.astype(dtype)
            b_vals = b_vals.at[left].set(merged_val)
            b_counts = b_counts.at[left].set(c_tot)
            return b_vals, b_counts, ptr - jnp.int32(1)

        return jax.lax.while_loop(
            needs_merge, merge_once, (block_vals, block_counts, top)
        )

    init_state: _State = (
        jnp.zeros((n,), dtype=dtype),
        jnp.zeros((n,), dtype=jnp.int32),
        jnp.int32(0),
    )
    block_vals, block_counts, top = jax.lax.fori_loop(0, n, push_step, init_state)
    active_counts = jnp.where(
        jnp.arange(n, dtype=jnp.int32) < top, block_counts, jnp.int32(0)
    )
    cum_counts = jnp.cumsum(active_counts)
    block_indices = jnp.searchsorted(
        cum_counts, jnp.arange(n, dtype=jnp.int32), side="right"
    )
    block_indices = jnp.clip(
        block_indices, jnp.int32(0), jnp.maximum(top - jnp.int32(1), jnp.int32(0))
    )
    return block_vals[block_indices]


def _dense_svd_factors(matrix: Array, /) -> tuple[Array, Array, Array]:
    """Compute economy SVD factors through phydrax.linalg.factorize."""
    factored = factorize(DenseLinearOperator(matrix), FactorizationPolicy("svd"))
    state = factored.prepared_solve.state
    if not isinstance(state, DenseSVDState):
        raise TypeError("Expected DenseSVDState from SVD factorization.")
    return state.u, state.singular_values, state.vh


def _compute_qis_eigenvalues(
    raw_evals: Array,
    n_eff: int,
    definition: RIECleaningDefinition,
    /,
) -> tuple[Array, Array, Array]:
    """Compute Ledoit-Wolf QIS shrunk eigenvalues with rank-deficiency guards."""
    p = raw_evals.shape[0]
    k = min(p, n_eff)
    c_val = float(p) / float(n_eff)
    c_arr = jnp.asarray(c_val, dtype=jnp.float64)
    h_val = (
        definition.bandwidth_scale
        * (min(c_val * c_val, 1.0 / (c_val * c_val)) ** 0.35)
        / (float(p) ** 0.35)
    )
    h_arr = jnp.asarray(h_val, dtype=jnp.float64)
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    floor = jnp.asarray(definition.eigenvalue_floor, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)

    top_evals = raw_evals[p - k :]
    max_eval = jnp.max(jnp.maximum(raw_evals, zero))
    rank_tol = jnp.maximum(
        jnp.asarray(
            100.0 * jnp.finfo(jnp.float64).eps * float(max(p, n_eff)),
            dtype=jnp.float64,
        )
        * max_eval,
        floor,
    )
    pos_mask = top_evals > rank_tol
    safe_evals = jnp.where(pos_mask, top_evals, one)
    inv_lam = jnp.where(pos_mask, one / safe_evals, zero)
    diff = inv_lam[None, :] - inv_lam[:, None]
    h_j = h_arr * inv_lam[None, :]
    denom = jnp.maximum(diff * diff + h_j * h_j, tiny)
    j_mask = pos_mask[None, :]
    k_pos = jnp.maximum(jnp.sum(pos_mask).astype(jnp.float64), one)
    theta = (
        jnp.sum(jnp.where(j_mask, inv_lam[None, :] * diff / denom, zero), axis=1) / k_pos
    )
    a_theta = (
        jnp.sum(jnp.where(j_mask, inv_lam[None, :] * h_j / denom, zero), axis=1) / k_pos
    )
    mean_inv_lam = jnp.sum(inv_lam) / k_pos
    has_pos = jnp.any(pos_mask)

    if p <= n_eff:
        real_part = (one - c_arr) + c_arr * theta
        imag_part = c_arr * a_theta
        delta_inv = inv_lam * (real_part * real_part + imag_part * imag_part)
        delta_pos = one / jnp.maximum(delta_inv, tiny)
        delta = jnp.where(pos_mask, delta_pos, floor)
    else:
        delta_inv_pos = inv_lam * (theta * theta + a_theta * a_theta)
        delta_pos = one / jnp.maximum(delta_inv_pos, tiny)
        delta_zero = jnp.where(
            has_pos,
            one / jnp.maximum((c_arr - one) * mean_inv_lam, tiny),
            floor,
        )
        delta_top = jnp.where(pos_mask, delta_pos, delta_zero)
        delta = jnp.concatenate(
            (jnp.full((p - k,), delta_zero, dtype=jnp.float64), delta_top), axis=0
        )

    if definition.isotonic:
        delta = _pava_nondecreasing(delta)
    delta = jnp.maximum(delta, floor)
    return delta, c_arr, h_arr


@checked
def clean_covariance_rie(
    sample_covariance: ArrayLike | CovarianceFit,
    sample_count: int | None,
    definition: RIECleaningDefinition,
    law: PhysicalLaw,
    /,
    *,
    demeaned: bool = True,
    source_id: str = "sample-covariance",
) -> RIECleaningResult:
    """Clean a sample covariance matrix via Ledoit–Wolf QIS/RIE on HermitianSpectrum."""
    if not isinstance(demeaned, (bool, np.bool_)):
        raise TypeError("demeaned must be a boolean.")
    is_demeaned = bool(demeaned)
    resolved_source = _nonempty_token(source_id, "source_id")
    if isinstance(sample_covariance, CovarianceFit):
        if sample_covariance.law_id != law.law_id:
            raise ValueError("RIE cleaning must preserve the fitted PhysicalLaw binding.")
        matrix = jnp.asarray(sample_covariance.covariance.matrix, dtype=jnp.float64)
        n_obs = (
            int(float(sample_covariance.effective_sample_count))
            if sample_count is None
            else _positive_int(sample_count, "sample_count")
        )
        resolved_source = canonical_fingerprint(
            {
                "kind": "fitted-covariance-rie",
                "data": sample_covariance.data_id,
                "definition": sample_covariance.definition_id,
                "law": sample_covariance.law_id,
            }
        )
    else:
        matrix = jnp.asarray(sample_covariance, dtype=jnp.float64)
        if sample_count is None:
            raise ValueError(
                "sample_count is required when passing a raw covariance matrix."
            )
        n_obs = _positive_int(sample_count, "sample_count")
    n_eff = n_obs - (1 if is_demeaned else 0)
    if n_eff < 1:
        raise ValueError(
            "RIE cleaning requires at least one effective degree of freedom "
            "(sample_count >= 2 when demeaned=True, >= 1 when demeaned=False)."
        )
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("sample_covariance must be a non-empty square 2D matrix.")

    spectrum = HermitianSpectrum(matrix)
    raw_evals = spectrum.eigenvalues
    evecs = spectrum.eigenvectors
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    floor = jnp.asarray(definition.eigenvalue_floor, dtype=jnp.float64)
    delta, c_arr, h_arr = _compute_qis_eigenvalues(raw_evals, n_eff, definition)

    trace_before = jnp.sum(jnp.maximum(raw_evals, jnp.asarray(0.0, dtype=jnp.float64)))
    if definition.preserve_trace:
        raw_delta_sum = jnp.sum(delta)
        scale = jnp.where(
            (trace_before > 0.0) & (raw_delta_sum > 0.0),
            trace_before / jnp.maximum(raw_delta_sum, tiny),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        delta = jnp.maximum(delta * scale, floor)

    cleaned_raw = (evecs * delta[None, :]) @ evecs.T
    cleaned = jnp.asarray(0.5, dtype=jnp.float64) * (cleaned_raw + cleaned_raw.T)
    trace_after = jnp.sum(delta)
    cond_before = jnp.max(jnp.abs(raw_evals)) / jnp.maximum(
        jnp.min(jnp.maximum(raw_evals, jnp.asarray(0.0, dtype=jnp.float64))), tiny
    )
    cond_after = jnp.max(delta) / jnp.maximum(jnp.min(delta), tiny)
    eff_rank = jnp.sum(delta > floor).astype(jnp.int32)
    valid = (
        spectrum.valid
        & jnp.all(jnp.isfinite(delta))
        & jnp.all(delta > 0.0)
        & jnp.all(jnp.isfinite(cleaned))
    )
    return RIECleaningResult(
        covariance=DenseCovariance(cleaned),
        raw_eigenvalues=raw_evals,
        cleaned_eigenvalues=delta,
        concentration_ratio=c_arr,
        bandwidth=h_arr,
        trace_before=trace_before,
        trace_after=trace_after,
        condition_before=cond_before,
        condition_after=cond_after,
        effective_rank=eff_rank,
        valid=valid,
        evidence=_geometry_evidence(
            resolved_source, definition.definition_id, "ledoit-wolf-qis-rie"
        ),
        source_id=resolved_source,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 2. Sparse Conditional-Independence Precision Network (GraphicalLasso)
# ---------------------------------------------------------------------------


@final
class PrecisionGraphDefinition(StrictModule):
    """Declared GraphicalLasso sparse precision-network estimation route."""

    penalty: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    step_size: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    edge_threshold: float = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        penalty: float = 0.05,
        max_iterations: int = 128,
        tolerance: float = 1.0e-5,
        step_size: float = 0.1,
        regularization: float = 1.0e-5,
        edge_threshold: float = 1.0e-3,
    ) -> None:
        pen = _nonnegative_float(penalty, "penalty")
        iters = _positive_int(max_iterations, "max_iterations")
        tol = _nonnegative_float(tolerance, "tolerance")
        step = _positive_float(step_size, "step_size")
        reg = _positive_float(regularization, "regularization")
        edge_th = _nonnegative_float(edge_threshold, "edge_threshold")
        self.penalty = pen
        self.max_iterations = iters
        self.tolerance = tol
        self.step_size = step
        self.regularization = reg
        self.edge_threshold = edge_th
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-precision-graph-definition",
                "penalty": pen,
                "max_iterations": iters,
                "tolerance": tol,
                "step_size": step,
                "regularization": reg,
                "edge_threshold": edge_th,
            }
        )


@final
class PrecisionGraphResult(StrictModule):
    """Sparse precision matrix, partial-correlation network, and GraphicalLasso evidence."""

    precision: Array
    covariance: DenseCovariance
    partial_correlation: Array
    adjacency: Array
    edge_count: Array
    sparsity: Array
    ml_fit: FitResult
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def fit_precision_graph(
    returns: ArrayLike | ReturnResult,
    definition: PrecisionGraphDefinition,
    law: PhysicalLaw,
    /,
    *,
    data_id: str = "returns",
    valid_mask: ArrayLike | None = None,
) -> PrecisionGraphResult:
    """Fit a sparse conditional-independence precision network via GraphicalLasso."""
    resolved_data = _nonempty_token(data_id, "data_id")
    if isinstance(returns, ReturnResult):
        plan = prepare_covariance(returns)
        batch = MLBatch(
            plan.values,
            feature_mask=plan.feature_mask,
            sample_mask=plan.sample_mask,
        )
        resolved_data = returns.result_id
    else:
        raw = jnp.asarray(returns, dtype=jnp.float64)
        if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] < 2:
            raise ValueError("returns must have shape (samples, assets) with both >= 2.")
        if valid_mask is None:
            sample_mask = jnp.ones((raw.shape[0],), dtype=jnp.bool_)
            feature_mask = jnp.ones(raw.shape, dtype=jnp.bool_)
        else:
            m = jnp.asarray(valid_mask, dtype=jnp.bool_)
            if m.shape == (raw.shape[0],):
                sample_mask = m
                feature_mask = jnp.broadcast_to(m[:, None], raw.shape)
            elif m.shape == raw.shape:
                feature_mask = m
                sample_mask = jnp.all(m, axis=-1)
            else:
                raise ValueError(
                    "valid_mask must have shape (samples,) or (samples, assets)."
                )
        batch = MLBatch(raw, feature_mask=feature_mask, sample_mask=sample_mask)

    recipe = GraphicalLasso(
        penalty=definition.penalty,
        max_iterations=definition.max_iterations,
        tolerance=definition.tolerance,
        step_size=definition.step_size,
        regularization=definition.regularization,
    )
    ml_fit = recipe.fit_batch(batch)
    raw_model = ml_fit.model.model
    if not isinstance(raw_model, CovarianceModel):
        raise TypeError(
            f"GraphicalLasso fit returned {type(raw_model).__name__}; expected CovarianceModel."
        )
    cov_model = raw_model
    precision = jnp.asarray(cov_model.precision, dtype=jnp.float64)
    precision = jnp.asarray(0.5, dtype=jnp.float64) * (precision + precision.T)
    p = precision.shape[0]
    diag = jnp.diag(precision)
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    inv_sqrt_diag = jnp.asarray(1.0, dtype=jnp.float64) / jnp.sqrt(
        jnp.maximum(diag, tiny)
    )
    eye_mask = jnp.eye(p, dtype=jnp.bool_)
    partial_corr = -precision * (inv_sqrt_diag[:, None] * inv_sqrt_diag[None, :])
    partial_corr = jnp.where(eye_mask, jnp.asarray(1.0, dtype=jnp.float64), partial_corr)
    partial_corr = jnp.clip(partial_corr, -1.0, 1.0)
    adjacency = (
        jnp.abs(partial_corr) > jnp.asarray(definition.edge_threshold, dtype=jnp.float64)
    ) & (~eye_mask)
    upper_edges = jnp.sum(jnp.triu(adjacency, k=1), dtype=jnp.int32)
    max_edges = max(1, p * (p - 1) // 2)
    sparsity = jnp.asarray(1.0, dtype=jnp.float64) - (
        upper_edges.astype(jnp.float64) / jnp.asarray(float(max_edges), dtype=jnp.float64)
    )
    precision_spec = HermitianSpectrum(precision)
    valid = (
        jnp.all(ml_fit.valid)
        & precision_spec.valid
        & jnp.all(precision_spec.eigenvalues > 0.0)
        & jnp.all(jnp.isfinite(cov_model.covariance))
    )
    return PrecisionGraphResult(
        precision=precision,
        covariance=DenseCovariance(cov_model.covariance),
        partial_correlation=partial_corr,
        adjacency=adjacency,
        edge_count=upper_edges,
        sparsity=sparsity,
        ml_fit=ml_fit,
        valid=valid,
        evidence=_geometry_evidence(
            resolved_data, definition.definition_id, "graphical-lasso-precision"
        ),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 3. Riemannian SPD Covariance Geometry & Grassmann Subspace Tracking
# ---------------------------------------------------------------------------


def _build_spd_manifold(
    dimension: int, metric: SPDMetricKind, tolerance: float, /
) -> BuresWassersteinSPDManifold | AffineInvariantSPDManifold:
    match metric:
        case "bures-wasserstein":
            return BuresWassersteinSPDManifold(dimension, tolerance=tolerance)
        case "affine-invariant":
            return AffineInvariantSPDManifold(dimension, tolerance=tolerance)
        case _:
            assert_never(metric)


@final
class RiemannianCovarianceTracker(StrictModule):
    """Geodesic SPD covariance tracker composing Bures–Wasserstein or affine-invariant metrics."""

    dimension: int = eqx.field(static=True)
    metric: SPDMetricKind = eqx.field(static=True)
    step_size: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    manifold: BuresWassersteinSPDManifold | AffineInvariantSPDManifold
    tracker_id: str = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        /,
        *,
        metric: SPDMetricKind = "bures-wasserstein",
        step_size: float = 0.25,
        tolerance: float = 1.0e-10,
    ) -> None:
        dim = _positive_int(dimension, "dimension")
        resolved_metric = parse(metric, SPDMetricKind, "metric")
        step = _positive_float(step_size, "step_size")
        if step > 1.0:
            raise ValueError("step_size must lie in (0, 1].")
        tol = _positive_float(tolerance, "tolerance")
        manifold = _build_spd_manifold(dim, resolved_metric, tol)
        self.dimension = dim
        self.metric = resolved_metric
        self.step_size = step
        self.tolerance = tol
        self.manifold = manifold
        self.tracker_id = canonical_fingerprint(
            {
                "kind": "finance-riemannian-covariance-tracker",
                "dimension": dim,
                "metric": resolved_metric,
                "step_size": step,
                "tolerance": tol,
            }
        )

    def step(self, current: ArrayLike, observation: ArrayLike, /) -> tuple[Array, Array]:
        """Advance one geodesic EWMA step on SPD(d) and return (next_cov, geodesic_distance)."""
        curr = jnp.asarray(current, dtype=jnp.float64)
        obs = jnp.asarray(observation, dtype=jnp.float64)
        tangent = self.manifold.log(curr, obs)
        nxt = self.manifold.exp(
            curr, jnp.asarray(self.step_size, dtype=jnp.float64) * tangent
        )
        dist_sq = self.manifold.squared_distance(curr, obs)
        dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.asarray(0.0, dtype=jnp.float64)))
        return nxt, dist

    def track(
        self, initial: ArrayLike, observations: ArrayLike, /
    ) -> tuple[Array, Array]:
        """Track a sequence of SPD covariance observations (T, d, d) via jax.lax.scan."""
        init_cov = jnp.asarray(initial, dtype=jnp.float64)
        obs_seq = jnp.asarray(observations, dtype=jnp.float64)
        if obs_seq.ndim != 3 or obs_seq.shape[1:] != (self.dimension, self.dimension):
            raise ValueError(
                f"observations must have shape (steps, {self.dimension}, {self.dimension})."
            )

        def scan_body(carry: Array, obs: Array) -> tuple[Array, tuple[Array, Array]]:
            nxt, dist = self.step(carry, obs)
            return nxt, (nxt, dist)

        _, (tracked, distances) = jax.lax.scan(scan_body, init_cov, obs_seq)
        return tracked, distances


def bures_wasserstein_covariance_step(
    current: ArrayLike,
    target: ArrayLike,
    /,
    *,
    step_size: float = 0.25,
    tolerance: float = 1.0e-10,
) -> tuple[Array, Array]:
    """Perform one exact Bures–Wasserstein geodesic interpolation step on SPD(d)."""
    curr = jnp.asarray(current, dtype=jnp.float64)
    tgt = jnp.asarray(target, dtype=jnp.float64)
    if curr.ndim != 2 or curr.shape[0] != curr.shape[1] or tgt.shape != curr.shape:
        raise ValueError("current and target must be matching square 2D SPD matrices.")
    tracker = RiemannianCovarianceTracker(
        curr.shape[0],
        metric="bures-wasserstein",
        step_size=step_size,
        tolerance=tolerance,
    )
    return tracker.step(curr, tgt)


@final
class CovarianceFrechetMeanResult(StrictModule):
    """Intrinsic Riemannian Fréchet mean of an SPD covariance ensemble."""

    mean: DenseCovariance
    frechet_result: FrechetMeanResult
    residual_norm: Array
    pairwise_distances: Array
    metric: SPDMetricKind = eqx.field(static=True)
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def covariance_frechet_mean(
    covariances: ArrayLike,
    law: PhysicalLaw,
    /,
    *,
    metric: SPDMetricKind = "bures-wasserstein",
    weights: ArrayLike | None = None,
    iterations: int = 16,
    step_size: float = 1.0,
    tolerance: float = 1.0e-10,
    data_id: str = "covariance-ensemble",
) -> CovarianceFrechetMeanResult:
    """Compute the intrinsic Fréchet/Karcher mean of SPD covariances via phydrax.metrix."""
    resolved_metric = parse(metric, SPDMetricKind, "metric")
    resolved_data = _nonempty_token(data_id, "data_id")
    covs = jnp.asarray(covariances, dtype=jnp.float64)
    if covs.ndim != 3 or covs.shape[0] < 1 or covs.shape[1] != covs.shape[2]:
        raise ValueError(
            "covariances must have shape (samples, dim, dim) with samples >= 1."
        )
    dim = covs.shape[1]
    manifold = _build_spd_manifold(
        dim, resolved_metric, _positive_float(tolerance, "tolerance")
    )
    result = frechet_mean(
        manifold,
        covs,
        weights=weights,
        iterations=iterations,
        step_size=step_size,
    )
    mean_mat = jnp.asarray(0.5, dtype=jnp.float64) * (result.point + result.point.T)
    dist_sq = jax.vmap(lambda mat: manifold.squared_distance(mean_mat, mat))(covs)
    distances = jnp.sqrt(jnp.maximum(dist_sq, jnp.asarray(0.0, dtype=jnp.float64)))
    valid = (
        manifold.contains(mean_mat)
        & jnp.isfinite(result.residual_norm)
        & jnp.all(jnp.isfinite(distances))
    )
    return CovarianceFrechetMeanResult(
        mean=DenseCovariance(mean_mat),
        frechet_result=result,
        residual_norm=result.residual_norm,
        pairwise_distances=distances,
        metric=resolved_metric,
        valid=valid,
        evidence=_geometry_evidence(
            resolved_data,
            canonical_fingerprint(
                {"kind": "covariance-frechet-mean", "metric": resolved_metric, "dim": dim}
            ),
            f"frechet-mean:{resolved_metric}",
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


@final
class GrassmannSubspaceResult(StrictModule):
    """Tracked dominant factor subspaces and principal-angle velocities on Grassmann(n, k)."""

    subspaces: Array
    principal_angles: Array
    geodesic_distances: Array
    projection_residuals: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def track_factor_subspace_grassmann(
    covariances: ArrayLike,
    rank: int,
    law: PhysicalLaw,
    /,
    *,
    step_size: float = 1.0,
    tolerance: float = 1.0e-6,
    data_id: str = "covariance-sequence",
) -> GrassmannSubspaceResult:
    """Track top-k covariance factor subspaces on GrassmannManifold(n, k) via lax.scan."""
    resolved_data = _nonempty_token(data_id, "data_id")
    k = _positive_int(rank, "rank")
    step = _positive_float(step_size, "step_size")
    if step > 1.0:
        raise ValueError("step_size must lie in (0, 1].")
    tol = _positive_float(tolerance, "tolerance")
    covs = jnp.asarray(covariances, dtype=jnp.float64)
    if covs.ndim != 3 or covs.shape[0] < 2 or covs.shape[1] != covs.shape[2]:
        raise ValueError("covariances must have shape (steps, dim, dim) with steps >= 2.")
    dim = covs.shape[1]
    if k >= dim:
        raise ValueError(
            "Grassmann factor rank must be strictly less than covariance dimension."
        )
    manifold = GrassmannManifold(dim, k, tolerance=tol)

    def extract_basis(mat: Array) -> tuple[Array, Array]:
        spec = HermitianSpectrum(mat)
        # Largest-eigenvalue eigenvectors in descending order.
        return spec.eigenvectors[:, -k:][:, ::-1], spec.valid

    raw_bases, spec_valid = jax.vmap(extract_basis)(covs)
    init_basis = raw_bases[0]

    def track_step(
        prev_q: Array, target_u: Array
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        # Align target representative to prev_q via orthogonal Procrustes on the fiber O(k).
        overlap = prev_q.T @ target_u
        u_svd, _, vh_svd = _dense_svd_factors(overlap)
        aligned_target = target_u @ (vh_svd.T @ u_svd.T)
        # Exact Grassmann geodesic exponential map (Edelman, Arias & Smith 1998).
        perp = manifold.project_tangent(prev_q, aligned_target)
        u_perp, s_sin, vh_perp = _dense_svd_factors(perp)
        target_angles = jnp.arcsin(
            jnp.clip(
                s_sin,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(1.0, dtype=jnp.float64),
            )
        )
        step_angles = jnp.asarray(step, dtype=jnp.float64) * target_angles
        v_perp = vh_perp.T
        next_q = (
            (prev_q @ v_perp) * jnp.cos(step_angles)[None, :]
            + u_perp * jnp.sin(step_angles)[None, :]
        ) @ vh_perp
        geo_dist = jnp.linalg.norm(step_angles)
        return next_q, (next_q, step_angles, geo_dist)

    _, (rest_q, angles, geo_dists) = jax.lax.scan(track_step, init_basis, raw_bases[1:])
    subspaces = jnp.concatenate((init_basis[None, :, :], rest_q), axis=0)
    residuals = jax.vmap(manifold.constraint_residual)(subspaces)
    valid = (
        jnp.all(spec_valid)
        & jnp.all(jnp.isfinite(subspaces))
        & jnp.all(residuals <= jnp.asarray(tol, dtype=jnp.float64))
        & jnp.all(jnp.isfinite(geo_dists))
    )
    return GrassmannSubspaceResult(
        subspaces=subspaces,
        principal_angles=angles,
        geodesic_distances=geo_dists,
        projection_residuals=residuals,
        valid=valid,
        evidence=_geometry_evidence(
            resolved_data,
            canonical_fingerprint(
                {
                    "kind": "grassmann-factor-subspace",
                    "dim": dim,
                    "rank": k,
                    "step_size": step,
                }
            ),
            "grassmann-subspace-tracker",
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 4. Rolling Correlation / Precision Topological Vineyards & Zigzag Regimes
# ---------------------------------------------------------------------------


def _correlation_distance_matrix(
    matrix: np.ndarray, /, *, is_correlation: bool
) -> np.ndarray:
    sym = 0.5 * (matrix + matrix.T)
    if is_correlation:
        clipped = np.clip(sym, -1.0, 1.0)
        dist = np.sqrt(np.maximum(2.0 * (1.0 - clipped), 0.0))
    else:
        # Treat as precision or affinity; convert via partial-correlation dissimilarity.
        diag = np.maximum(np.diag(sym), 1.0e-12)
        inv_sqrt = 1.0 / np.sqrt(diag)
        pcorr = np.clip(-sym * np.outer(inv_sqrt, inv_sqrt), -1.0, 1.0)
        dist = np.sqrt(np.maximum(2.0 * (1.0 - np.abs(pcorr)), 0.0))
    np.fill_diagonal(dist, 0.0)
    return dist


def _complete_correlation_complex(
    num_assets: int, max_dimension: int, /
) -> tuple[CellSubcomplex, tuple[np.ndarray, ...]]:
    # Rows of I_N lie on a regular simplex with all pairwise distances sqrt(2);
    # radius=2.0 gives a certified margin > 0.58 for every simplex up to max_dimension.
    vr = vietoris_rips_complex(
        np.eye(num_assets, dtype=np.float64),
        2.0,
        policy=PointCloudComplexPolicy(maximum_dimension=max_dimension),
    )
    masks = tuple(
        np.ones((entity_set.count,), dtype=np.bool_)
        for entity_set in vr.topology.entity_sets
    )
    subcomplex = CellSubcomplex(vr.topology, masks)
    simplices = tuple(np.asarray(level, dtype=np.int32) for level in vr.simplices)
    return subcomplex, simplices


def _simplex_diameters(
    distance_matrix: np.ndarray, simplices: tuple[np.ndarray, ...], /
) -> list[np.ndarray]:
    values: list[np.ndarray] = [np.zeros((simplices[0].shape[0],), dtype=np.float64)]
    for degree in range(1, len(simplices)):
        cells = simplices[degree]
        if cells.shape[0] == 0:
            values.append(np.zeros((0,), dtype=np.float64))
        else:
            sub = distance_matrix[cells[:, :, None], cells[:, None, :]]
            values.append(np.max(sub, axis=(1, 2)).astype(np.float64, copy=False))
    return values


@final
class CorrelationVineyardResult(StrictModule):
    """Rolling correlation-complex persistence vineyard, images, Betti curves, and Wasserstein shifts."""

    vineyard: VineyardResult
    betti_curves_h0: Array
    betti_curves_h1: Array
    persistence_images_h0: Array
    persistence_images_h1: Array
    wasserstein_distances: Array
    thresholds: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def evaluate_correlation_vineyard(
    matrices: ArrayLike,
    law: PhysicalLaw,
    /,
    *,
    times: ArrayLike | None = None,
    max_dimension: int = 2,
    is_correlation: bool = True,
    num_thresholds: int = 16,
    image_resolution: int = 8,
    image_bandwidth: float = 0.15,
    data_id: str = "rolling-correlation",
) -> CorrelationVineyardResult:
    """Compute exact persistence vineyards, Betti curves, persistence images, and Wasserstein shifts."""
    resolved_data = _nonempty_token(data_id, "data_id")
    max_dim = _positive_int(max_dimension, "max_dimension")
    n_thresh = _positive_int(num_thresholds, "num_thresholds")
    img_res = _positive_int(image_resolution, "image_resolution")
    bw = _positive_float(image_bandwidth, "image_bandwidth")
    mats = np.asarray(matrices, dtype=np.float64)
    if (
        mats.ndim != 3
        or mats.shape[0] < 1
        or mats.shape[1] != mats.shape[2]
        or mats.shape[1] < 3
    ):
        raise ValueError(
            "matrices must have shape (windows, assets, assets) with assets >= 3."
        )
    if not np.all(np.isfinite(mats)):
        raise ValueError("matrices must contain only finite entries.")
    num_windows, num_assets, _ = mats.shape
    if times is None:
        time_arr = jnp.arange(num_windows, dtype=jnp.float64)
    else:
        times_host = np.asarray(times, dtype=np.float64)
        if times_host.shape != (num_windows,):
            raise ValueError("times must match the number of correlation windows.")
        if not np.all(np.isfinite(times_host)):
            raise ValueError("times must contain only finite entries.")
        time_arr = jnp.asarray(times_host, dtype=jnp.float64)

    ambient, simplices = _complete_correlation_complex(
        num_assets, min(max_dim, num_assets - 1)
    )
    filtrations: list[CellFiltration] = []
    for w in range(num_windows):
        dist_mat = _correlation_distance_matrix(mats[w], is_correlation=is_correlation)
        filt_vals = _simplex_diameters(dist_mat, simplices)
        filtrations.append(
            CellFiltration(
                ambient,
                filt_vals,
                source_id=f"{resolved_data}:window:{w}",
            )
        )
    vineyard = compute_vineyard(filtrations, time_arr, coefficients=PrimeField(2))

    thresholds = jnp.linspace(0.0, 2.0, n_thresh, dtype=jnp.float64)
    birth_grid = jnp.linspace(0.0, 2.0, img_res, dtype=jnp.float64)
    pers_grid = jnp.linspace(0.0, 2.0, img_res, dtype=jnp.float64)
    policy_h0 = PersistenceFeaturePolicy(0, include_essential=False)
    policy_h1 = PersistenceFeaturePolicy(1, include_essential=False)
    policy_h0_betti = PersistenceFeaturePolicy(0, include_essential=True)
    policy_h1_betti = PersistenceFeaturePolicy(1, include_essential=True)

    diagrams = tuple(snap.diagram() for snap in vineyard.snapshots)
    capacity = max(1, max(diag.interval_count for diag in diagrams))
    packed_list = tuple(PackedPersistenceDiagram(diag, capacity) for diag in diagrams)

    betti_h0 = jnp.stack(
        [betti_curve(packed, policy_h0_betti, thresholds) for packed in packed_list]
    )
    betti_h1 = jnp.stack(
        [betti_curve(packed, policy_h1_betti, thresholds) for packed in packed_list]
    )
    img_h0 = jnp.stack(
        [
            persistence_image(packed, policy_h0, birth_grid, pers_grid, bandwidth=bw)
            for packed in packed_list
        ]
    )
    img_h1 = jnp.stack(
        [
            persistence_image(packed, policy_h1, birth_grid, pers_grid, bandwidth=bw)
            for packed in packed_list
        ]
    )
    if num_windows > 1:
        w_results = tuple(
            diagram_wasserstein_distance(left, right, order=2.0, ground_order=2.0)
            for left, right in zip(diagrams[:-1], diagrams[1:], strict=True)
        )
        w_dists = jnp.stack([res.distance for res in w_results])
        w_valid = jnp.all(jnp.stack([res.valid for res in w_results]))
    else:
        w_dists = jnp.zeros((0,), dtype=jnp.float64)
        w_valid = jnp.asarray(True, dtype=jnp.bool_)

    valid = (
        w_valid
        & jnp.all(jnp.isfinite(img_h0))
        & jnp.all(jnp.isfinite(img_h1))
        & jnp.all(jnp.isfinite(w_dists))
    )
    return CorrelationVineyardResult(
        vineyard=vineyard,
        betti_curves_h0=betti_h0,
        betti_curves_h1=betti_h1,
        persistence_images_h0=img_h0,
        persistence_images_h1=img_h1,
        wasserstein_distances=w_dists,
        thresholds=thresholds,
        valid=valid,
        evidence=_geometry_evidence(
            resolved_data,
            canonical_fingerprint(
                {
                    "kind": "correlation-vineyard",
                    "assets": num_assets,
                    "windows": num_windows,
                    "max_dimension": max_dim,
                    "is_correlation": bool(is_correlation),
                }
            ),
            "topology-vineyard-vietoris-rips",
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


@final
class ZigzagRegimeResult(StrictModule):
    """Exact zigzag homology regime-transition history on rolling correlation complexes."""

    zigzag: ZigzagTopologyResult
    window_betti_numbers: Array
    transition_operation_counts: Array
    distance_threshold: float = eqx.field(static=True)
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def evaluate_zigzag_regimes(
    matrices: ArrayLike,
    distance_threshold: float,
    law: PhysicalLaw,
    /,
    *,
    max_dimension: int = 2,
    is_correlation: bool = True,
    data_id: str = "rolling-correlation-zigzag",
) -> ZigzagRegimeResult:
    """Compute exact zigzag Betti evolution across rolling thresholded correlation complexes."""
    resolved_data = _nonempty_token(data_id, "data_id")
    threshold = _positive_float(distance_threshold, "distance_threshold")
    max_dim = _positive_int(max_dimension, "max_dimension")
    mats = np.asarray(matrices, dtype=np.float64)
    if (
        mats.ndim != 3
        or mats.shape[0] < 1
        or mats.shape[1] != mats.shape[2]
        or mats.shape[1] < 3
    ):
        raise ValueError(
            "matrices must have shape (windows, assets, assets) with assets >= 3."
        )
    if not np.all(np.isfinite(mats)):
        raise ValueError("matrices must contain only finite entries.")
    num_windows, num_assets, _ = mats.shape
    ambient, simplices = _complete_correlation_complex(
        num_assets, min(max_dim, num_assets - 1)
    )
    window_masks: list[list[np.ndarray]] = []
    for w in range(num_windows):
        dist_mat = _correlation_distance_matrix(mats[w], is_correlation=is_correlation)
        diams = _simplex_diameters(dist_mat, simplices)
        masks_w = [np.ones((num_assets,), dtype=np.bool_)]
        for deg in range(1, len(simplices)):
            masks_w.append(diams[deg] <= threshold)
        window_masks.append(masks_w)

    operations: list[ZigzagCellOperation] = []
    window_end_indices: list[int] = [0]
    transition_counts: list[int] = []
    for w in range(num_windows - 1):
        prev_m = window_masks[w]
        next_m = window_masks[w + 1]
        count_before = len(operations)
        # Remove higher-degree cells before their faces to preserve simplicial closure.
        for deg in range(len(simplices) - 1, 0, -1):
            removed = np.flatnonzero(prev_m[deg] & ~next_m[deg])
            for cell in removed:
                operations.append(ZigzagCellOperation("remove", deg, int(cell)))
        # Insert lower-degree faces before higher-degree cofaces to preserve closure.
        for deg in range(1, len(simplices)):
            inserted = np.flatnonzero(~prev_m[deg] & next_m[deg])
            for cell in inserted:
                operations.append(ZigzagCellOperation("insert", deg, int(cell)))
        transition_counts.append(len(operations) - count_before)
        window_end_indices.append(len(operations))

    zigzag = compute_zigzag_topology(
        ambient,
        window_masks[0],
        operations,
        coefficients=PrimeField(2),
    )
    end_idx = jnp.asarray(window_end_indices, dtype=jnp.int32)
    window_betti = zigzag.betti_history[end_idx]
    valid = jnp.all(window_betti >= 0)
    return ZigzagRegimeResult(
        zigzag=zigzag,
        window_betti_numbers=window_betti,
        transition_operation_counts=jnp.asarray(transition_counts, dtype=jnp.int32),
        distance_threshold=threshold,
        valid=valid,
        evidence=_geometry_evidence(
            resolved_data,
            canonical_fingerprint(
                {
                    "kind": "correlation-zigzag",
                    "assets": num_assets,
                    "windows": num_windows,
                    "threshold": threshold,
                    "max_dimension": max_dim,
                }
            ),
            "topology-zigzag-homology",
        ),
        data_id=resolved_data,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 5. PGM Discrete Contagion / Coupled Regime Graph Inference
# ---------------------------------------------------------------------------


@final
class DiscreteContagionGraph(StrictModule):
    """Coupled discrete regime or default contagion factor graph built over phydrax.pgm."""

    graph: DiscreteFactorGraph
    edges: Array
    fields: Array
    couplings: Array
    node_count: int = eqx.field(static=True)
    num_states: int = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    @classmethod
    def from_ising(
        cls,
        fields: ArrayLike,
        edges: ArrayLike,
        couplings: ArrayLike,
        /,
        *,
        name: str = "entities",
    ) -> DiscreteContagionGraph:
        """Build a binary Ising contagion graph with spin convention s_i = 2 x_i - 1."""
        field_arr = jnp.asarray(fields, dtype=jnp.float64)
        if field_arr.ndim != 1 or field_arr.shape[0] < 1:
            raise ValueError("Ising fields must be a non-empty 1D vector.")
        edge_arr = jnp.asarray(edges, dtype=jnp.int32)
        coupling_arr = jnp.asarray(couplings, dtype=jnp.float64)
        fg = ising_factor_graph(field_arr, edge_arr, coupling_arr, name=name)
        graph_id = canonical_fingerprint(
            {
                "kind": "discrete-contagion-ising",
                "structure": fg.structure_id,
                "fields": array_tree_fingerprint(field_arr),
                "couplings": array_tree_fingerprint(coupling_arr),
            }
        )
        return cls(
            graph=fg,
            edges=edge_arr,
            fields=field_arr,
            couplings=coupling_arr,
            node_count=field_arr.shape[0],
            num_states=2,
            graph_id=graph_id,
        )

    @classmethod
    def from_potts(
        cls,
        unary_log_potentials: ArrayLike,
        edges: ArrayLike,
        pairwise_log_potentials: ArrayLike,
        /,
        *,
        name: str = "entities",
    ) -> DiscreteContagionGraph:
        """Build a multi-state Potts coupled-regime contagion factor graph."""
        unary_arr = jnp.asarray(unary_log_potentials, dtype=jnp.float64)
        if unary_arr.ndim != 2 or unary_arr.shape[0] < 1 or unary_arr.shape[1] < 2:
            raise ValueError(
                "unary_log_potentials must have shape (node_count, num_states) with num_states >= 2."
            )
        edge_arr = jnp.asarray(edges, dtype=jnp.int32)
        pair_arr = jnp.asarray(pairwise_log_potentials, dtype=jnp.float64)
        fg = potts_factor_graph(unary_arr, edge_arr, pair_arr, name=name)
        graph_id = canonical_fingerprint(
            {
                "kind": "discrete-contagion-potts",
                "structure": fg.structure_id,
                "unary": array_tree_fingerprint(unary_arr),
                "pairwise": array_tree_fingerprint(pair_arr),
            }
        )
        return cls(
            graph=fg,
            edges=edge_arr,
            fields=unary_arr,
            couplings=pair_arr,
            node_count=unary_arr.shape[0],
            num_states=unary_arr.shape[1],
            graph_id=graph_id,
        )


@final
class ContagionInferenceResult(StrictModule):
    """Exact or belief-propagation node marginals and partition evidence for contagion graphs."""

    node_marginals: Array
    log_normalizer: Array
    valid: Array
    backend: (
        JunctionTreeResult
        | AdvancedBeliefPropagationResult
        | SumProductBeliefPropagationResult
    )
    exact: bool = eqx.field(static=True)
    method: ContagionInferenceMethod = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


def _node_marginals_from_junction_tree(
    result: JunctionTreeResult, node_count: int, num_states: int, /
) -> Array:
    marginals: list[Array] = []
    for node in range(node_count):
        found: Array | None = None
        for clique, probs in zip(
            result.plan.cliques, result.clique_probabilities, strict=True
        ):
            if node in clique:
                axis = clique.index(node)
                sum_axes = tuple(idx for idx in range(len(clique)) if idx != axis)
                marg = jnp.sum(probs, axis=sum_axes) if sum_axes else probs
                found = marg
                break
        if found is None:
            raise ValueError(
                f"Node {node} is absent from all calibrated junction-tree cliques."
            )
        if found.shape != (num_states,):
            raise ValueError(
                f"Calibrated marginal for node {node} has shape {found.shape}; "
                f"expected ({num_states},)."
            )
        marginals.append(found)
    return jnp.stack(marginals, axis=0)


@checked
def infer_contagion_marginals(
    contagion_graph: DiscreteContagionGraph,
    law: PhysicalLaw,
    /,
    *,
    method: ContagionInferenceMethod = "junction-tree",
    evidence_log_potentials: ArrayLike | None = None,
    maximum_steps: int = 200,
    relaxation: float = 0.8,
) -> ContagionInferenceResult:
    """Infer exact (junction-tree) or BP/implicit-BP node marginals on a contagion graph."""
    resolved_method = parse(method, ContagionInferenceMethod, "method")
    steps = _positive_int(maximum_steps, "maximum_steps")
    relax = _positive_float(relaxation, "relaxation")
    if relax > 1.0:
        raise ValueError("relaxation must lie in (0, 1].")
    flat_evidence: Array | None = None
    if evidence_log_potentials is not None:
        ev = jnp.asarray(evidence_log_potentials, dtype=jnp.float64)
        expected_shape = (contagion_graph.node_count, contagion_graph.num_states)
        if ev.shape != expected_shape:
            raise ValueError(
                f"evidence_log_potentials must have shape {expected_shape}; got {ev.shape}."
            )
        flat_evidence = ev.reshape((-1,))

    graph = contagion_graph.graph
    match resolved_method:
        case "junction-tree":
            ve_plan = plan_variable_elimination(graph)
            jt_plan = plan_junction_tree(ve_plan)
            jt_res = junction_tree_calibrate(jt_plan, evidence=flat_evidence)
            marginals = _node_marginals_from_junction_tree(
                jt_res, contagion_graph.node_count, contagion_graph.num_states
            )
            return ContagionInferenceResult(
                node_marginals=marginals,
                log_normalizer=jt_res.elimination.log_normalizer,
                valid=jt_res.valid & jnp.all(jnp.isfinite(marginals)),
                backend=jt_res,
                exact=True,
                method="junction-tree",
                evidence=_geometry_evidence(
                    contagion_graph.graph_id,
                    jt_plan.plan_id,
                    "pgm-junction-tree-exact",
                ),
                graph_id=contagion_graph.graph_id,
                law_id=law.law_id,
            )
        case "implicit-bp":
            bp_method = SumProductBeliefPropagation(maximum_steps=steps, relaxation=relax)
            prepared = prepare_belief_propagation(graph, bp_method)
            init_state = initialize_belief_propagation(prepared, evidence=flat_evidence)
            adv_res = run_implicit_belief_propagation(prepared, init_state)
            marginals = jnp.exp(
                adv_res.inference.variable_log_probabilities.values
            ).reshape((contagion_graph.node_count, contagion_graph.num_states))
            return ContagionInferenceResult(
                node_marginals=marginals,
                log_normalizer=adv_res.inference.log_normalizer,
                valid=adv_res.inference.valid & jnp.all(jnp.isfinite(marginals)),
                backend=adv_res,
                exact=adv_res.inference.marginals_exact,
                method="implicit-bp",
                evidence=_geometry_evidence(
                    contagion_graph.graph_id,
                    prepared.plan_id,
                    "pgm-implicit-belief-propagation",
                ),
                graph_id=contagion_graph.graph_id,
                law_id=law.law_id,
            )
        case "belief-propagation":
            bp_method = SumProductBeliefPropagation(maximum_steps=steps, relaxation=relax)
            prepared = prepare_belief_propagation(graph, bp_method)
            init_state = initialize_belief_propagation(prepared, evidence=flat_evidence)
            bp_raw = run_belief_propagation(prepared, init_state)
            if not isinstance(bp_raw, SumProductBeliefPropagationResult):
                raise TypeError(
                    f"Expected SumProductBeliefPropagationResult; got {type(bp_raw).__name__}."
                )
            bp_res = bp_raw
            marginals = jnp.exp(bp_res.variable_log_probabilities.values).reshape(
                (contagion_graph.node_count, contagion_graph.num_states)
            )
            return ContagionInferenceResult(
                node_marginals=marginals,
                log_normalizer=bp_res.log_normalizer,
                valid=bp_res.valid & jnp.all(jnp.isfinite(marginals)),
                backend=bp_res,
                exact=bp_res.marginals_exact,
                method="belief-propagation",
                evidence=_geometry_evidence(
                    contagion_graph.graph_id,
                    prepared.plan_id,
                    "pgm-sum-product-belief-propagation",
                ),
                graph_id=contagion_graph.graph_id,
                law_id=law.law_id,
            )
        case _:
            assert_never(resolved_method)


__all__ = [
    "ContagionInferenceMethod",
    "ContagionInferenceResult",
    "CorrelationVineyardResult",
    "CovarianceFrechetMeanResult",
    "DiscreteContagionGraph",
    "GrassmannSubspaceResult",
    "PrecisionGraphDefinition",
    "PrecisionGraphResult",
    "RIECleaningDefinition",
    "RIECleaningResult",
    "RiemannianCovarianceTracker",
    "SPDMetricKind",
    "ZigzagRegimeResult",
    "bures_wasserstein_covariance_step",
    "clean_covariance_rie",
    "covariance_frechet_mean",
    "evaluate_correlation_vineyard",
    "evaluate_zigzag_regimes",
    "fit_precision_graph",
    "infer_contagion_marginals",
    "track_factor_subspace_grassmann",
]
