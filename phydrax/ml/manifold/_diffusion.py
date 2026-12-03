#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Coifman-Lafon diffusion maps and connection-Laplacian spectral embeddings."""

from __future__ import annotations

import math
from collections import deque
from typing import (
    Any,
    assert_never,
    ClassVar,
    final,
    Literal,
    NamedTuple,
    NoReturn,
    TypeAlias,
)

import equinox as eqx
import jax
import jax.core as jcore
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._differentiation import (
    DerivativeContract,
    DerivativeRegularity,
    DerivativeRoute,
    DerivativeSurface,
    GradientLevel,
    SurfaceDerivative,
)
from ..._model import ModelBinding
from ..._model._array import value_derivative_contract
from ..._trainable import fixed_field
from ..._validation import finite_real_scalar, positive_integer
from ...graph._manifold_graph import (
    estimate_local_tangent_frames,
    manifold_heat_kernel_graph,
    procrustes_edge_transports,
)
from ...graph._sheaf import SheafLaplacianOperator
from ...graph._transport import (
    AbstractEdgeTransport,
    FixedMatrixEdgeTransport,
    IdentityEdgeTransport,
)
from ...linalg import FailurePolicy
from ...linalg.eigen import (
    Eigenproblem,
    eigensolve,
    EigenSolvePolicy,
    EigenSolveStatus,
    EigenTolerancePolicy,
    LOBPCG,
)
from ...sparse import EdgeRelation, route_reduce
from ...typing import parse
from .._batch import MLBatch
from .._contracts import (
    AbstractRecipe,
    FitResult,
    ML_NONCONVERGED,
    ML_RANK_DEFICIENT,
    prediction_fit_contract,
)
from .._schema import AbstractFittedModel
from ._common import (
    _BLOCKWISE_BINDING,
    _canonicalize_columns,
    _case_count,
    _fit_status,
    _HARD_NEIGHBOR_EXTENSION_CONTRACT,
    _prepare_queries,
    _restore_queries,
    _stable_hermitian_eigh,
    _TRANSDUCTIVE_CONTRACT,
    build_neighbor_graph,
    ManifoldDiagnostics,
)


ConnectionFrameMode: TypeAlias = Literal["local_pca", "identity"]

# Full-kernel Gaussian Nyström extension is C^infinity smooth in query coordinates.
_SMOOTH_DIFFUSION_CONTRACT = value_derivative_contract(DerivativeRegularity.smooth())
_DENSE_CONNECTION_THRESHOLD = 1024
_DEGREE_TOLERANCE = 1e-12


def _require_positive_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {result}.")
    return result


def _require_nonnegative_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {result}.")
    return result


def _require_unit_interval_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must lie in [0.0, 1.0], got {result}.")
    return result


def _pairwise_sqdist(left: Array, right: Array, /) -> Array:
    """Compute exact-difference squared Euclidean distances without cancellation."""

    def row_sqdist(point: Array, /) -> Array:
        diff = right - point[None, :]
        return jnp.sum(jnp.real(diff * jnp.conj(diff)), axis=-1)

    return jax.vmap(row_sqdist)(left)


def _safe_fiber_norm(values: Array, /) -> Array:
    """Compute Euclidean fiber norms with exact zeros and finite zero gradients."""
    dtype = values.real.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    sq_norm = jnp.sum(jnp.real(values * jnp.conj(values)), axis=-1)
    positive = sq_norm > zero
    safe_sq = jnp.where(positive, sq_norm, one)
    return jnp.where(positive, jnp.sqrt(safe_sq), zero)


def _prepare_manifold_batch(
    batch: MLBatch,
    /,
    *,
    require_real: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
    """Validate and mask a batch while separating nonfinite active inputs from masks."""
    x = batch.dense_features()
    if x.dtype == jnp.bool_:
        raise TypeError("Manifold features must have a numeric dtype, got bool.")
    if require_real and jnp.issubdtype(x.dtype, jnp.complexfloating):
        raise TypeError(
            f"Connection spectral embedding requires real features, got {x.dtype!r}."
        )
    if not jnp.issubdtype(x.dtype, jnp.inexact):
        x = x.astype(jnp.float32)

    real_dtype = x.real.dtype
    weights = batch.effective_weight("statistical").astype(real_dtype)
    weights = eqx.error_if(
        weights,
        jnp.any(~jnp.isfinite(weights) | (weights < jnp.asarray(0.0, dtype=real_dtype))),
        "Manifold sample weights must be finite and nonnegative.",
    )
    column_mask = jnp.any(batch.feature_mask & batch.sample_mask[..., None], axis=-2)
    feature_valid = jnp.all(batch.feature_mask | ~column_mask[..., None, :], axis=-1)
    row_finite = jnp.all(
        jnp.isfinite(jnp.real(x)) & jnp.isfinite(jnp.imag(x)),
        axis=-1,
    )
    candidate_active = (
        batch.sample_mask & feature_valid & (weights > jnp.asarray(0.0, dtype=real_dtype))
    )
    inputs_finite = jnp.all(~candidate_active | row_finite, axis=-1)
    active = candidate_active & row_finite
    safe_x = jnp.where(
        active[..., None] & column_mask[..., None, :],
        x,
        jnp.zeros((), dtype=x.dtype),
    )
    active_feature_count = jnp.sum(column_mask, axis=-1, dtype=jnp.int32)
    return safe_x, active, column_mask, inputs_finite, active_feature_count


def _diffusion_power_scales(eigenvalues: Array, diffusion_time: float, /) -> Array:
    """Compute ``max(eigenvalues, 0) ** diffusion_time`` without zero-power NaN grads."""
    dtype = eigenvalues.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    clamped = jnp.maximum(eigenvalues, zero)
    if diffusion_time == 0.0:
        return jnp.ones_like(clamped)
    if diffusion_time == 1.0:
        return clamped
    positive = clamped > zero
    safe = jnp.where(positive, clamped, one)
    exponent = jnp.asarray(diffusion_time, dtype=dtype)
    return jnp.where(positive, jnp.power(safe, exponent), zero)


def _nystrom_row_weights(
    d2: Array,
    valid_mask: Array,
    density: Array,
    *,
    bandwidth: float,
    alpha: float,
) -> Array:
    """Compute Coifman-Lafon Markov weights ``p(x, x_j)`` via shifted exponentials."""
    dtype = d2.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    four_h = jnp.asarray(4.0 * bandwidth, dtype=dtype)

    logits = -d2 / four_h
    if alpha > 0.0:
        safe_q = jnp.where(valid_mask, jnp.maximum(density, tiny), one)
        logits = logits - jnp.asarray(alpha, dtype=dtype) * jnp.log(safe_q)

    masked_logits = jnp.where(valid_mask, logits, jnp.asarray(-jnp.inf, dtype=dtype))
    max_logit = jnp.max(masked_logits, axis=-1, keepdims=True)
    safe_max = jnp.where(jnp.isfinite(max_logit), max_logit, zero)
    shifted = jnp.where(valid_mask, logits - safe_max, zero)
    weights = jnp.where(valid_mask, jnp.exp(shifted), zero)
    row_sum = jnp.sum(weights, axis=-1, keepdims=True)
    return weights / jnp.maximum(row_sum, tiny)


def _diffusion_map_one(
    x: Array,
    active: Array,
    knn_adjacency: Array | None,
    *,
    n_components: int,
    bandwidth: float,
    alpha: float,
    diffusion_time: float,
) -> tuple[Array, Array, Array, Array, Array]:
    """Run Coifman-Lafon diffusion map eigendecomposition for one case."""
    n = active.shape[0]
    dtype = x.real.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    four_h = jnp.asarray(4.0 * bandwidth, dtype=dtype)

    d2 = _pairwise_sqdist(x, x)
    diag = jnp.eye(n, dtype=jnp.bool_)
    d2 = jnp.where(diag, zero, half * (d2 + d2.T))

    pair_active = active[:, None] & active[None, :]
    support = (
        pair_active if knn_adjacency is None else pair_active & (knn_adjacency | diag)
    )
    k_mat = jnp.where(support, jnp.exp(-jnp.where(support, d2, zero) / four_h), zero)
    k_mat = half * (k_mat + k_mat.T)

    density = jnp.sum(k_mat, axis=-1)
    safe_q = jnp.where(active, jnp.maximum(density, tiny), one)
    if alpha > 0.0:
        q_inv_alpha = jnp.where(
            active, jnp.power(safe_q, jnp.asarray(-alpha, dtype=dtype)), zero
        )
        k_alpha = q_inv_alpha[:, None] * k_mat * q_inv_alpha[None, :]
    else:
        k_alpha = k_mat
    k_alpha = half * (k_alpha + k_alpha.T)

    degree = jnp.sum(k_alpha, axis=-1)
    safe_deg = jnp.where(active, jnp.maximum(degree, tiny), one)
    inv_sqrt_d = jnp.where(active, jax.lax.rsqrt(safe_deg), zero)
    m_sym = inv_sqrt_d[:, None] * k_alpha * inv_sqrt_d[None, :]
    m_sym = jnp.where(pair_active, half * (m_sym + m_sym.T), zero)

    sqrt_d = jnp.where(active, jnp.sqrt(safe_deg), zero)
    v0_norm = jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(sqrt_d)), tiny))
    v0 = jnp.where(active, sqrt_d / v0_norm, zero)

    # Diagonalize -M_s with inactive diagonal shifted to +2.0 so stationary v0 sits
    # strictly at index 0 and inactive unit vectors sit strictly above 1.0.
    neg_op = -m_sym + jnp.diag(jnp.where(active, zero, two))
    _evals, all_vecs = _stable_hermitian_eigh(neg_op, protected=v0)
    u = _canonicalize_columns(all_vecs[:, 1 : 1 + n_components])
    u = jnp.where(active[:, None], u, zero)

    eigenvalues = ein.contract("im,ij,jm->m", u, m_sym, u)
    eigenvectors = jnp.where(active[:, None], inv_sqrt_d[:, None] * u, zero)
    scales = _diffusion_power_scales(eigenvalues, diffusion_time)
    embedding = eigenvectors * scales[None, :]
    return density, degree, eigenvalues, eigenvectors, embedding


@final
class DiffusionMapModel(AbstractFittedModel):
    """Coifman-Lafon diffusion map with smooth or k-NN Nyström extension."""

    training_points: Array = fixed_field()
    training_mask: Array = fixed_field()
    feature_mask: Array = fixed_field()
    density: Array = fixed_field()
    degree: Array = fixed_field()
    eigenvalues: Array = fixed_field()
    eigenvectors: Array = fixed_field()
    embedding: Array = fixed_field()
    bandwidth: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    diffusion_time: float = eqx.field(static=True)
    n_neighbors: int | None = eqx.field(static=True)
    eigenvector_eps: float = eqx.field(static=True)
    case_shape: tuple[int, ...] = eqx.field(static=True)
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    _input_binding: ClassVar[ModelBinding] = _BLOCKWISE_BINDING

    def __init__(
        self,
        training_points: ArrayLike,
        training_mask: ArrayLike,
        feature_mask: ArrayLike,
        density: ArrayLike,
        degree: ArrayLike,
        eigenvalues: ArrayLike,
        eigenvectors: ArrayLike,
        embedding: ArrayLike,
        *,
        bandwidth: float,
        alpha: float,
        diffusion_time: float,
        n_neighbors: int | None,
        eigenvector_eps: float,
        case_shape: tuple[int, ...],
    ) -> None:
        bw = _require_positive_float(bandwidth, "bandwidth")
        alpha_val = _require_unit_interval_float(alpha, "alpha")
        t_val = _require_nonnegative_float(diffusion_time, "diffusion_time")
        k_val = (
            None if n_neighbors is None else positive_integer(n_neighbors, "n_neighbors")
        )
        eps_val = _require_positive_float(eigenvector_eps, "eigenvector_eps")
        cases = tuple(case_shape)
        points = jnp.asarray(training_points)
        mask = jnp.asarray(training_mask, dtype=jnp.bool_)
        feat_mask = jnp.asarray(feature_mask, dtype=jnp.bool_)
        dens = jnp.asarray(density)
        deg = jnp.asarray(degree)
        evals = jnp.asarray(eigenvalues)
        evecs = jnp.asarray(eigenvectors)
        emb = jnp.asarray(embedding)

        self.training_points = points
        self.training_mask = mask
        self.feature_mask = feat_mask
        self.density = dens
        self.degree = deg
        self.eigenvalues = evals
        self.eigenvectors = evecs
        self.embedding = emb
        self.bandwidth = bw
        self.alpha = alpha_val
        self.diffusion_time = t_val
        self.n_neighbors = k_val
        self.eigenvector_eps = eps_val
        self.case_shape = cases
        self.in_size = points.shape[-1]
        self.out_size = emb.shape[-1]

    def _prediction_contract(self) -> DerivativeContract:
        if self.n_neighbors is None:
            return _SMOOTH_DIFFUSION_CONTRACT
        return _HARD_NEIGHBOR_EXTENSION_CONTRACT

    def __call__(self, x: Any, /, *, key: Any = None) -> Array:
        del key
        queries, query_shape, _ = _prepare_queries(
            x, case_shape=self.case_shape, feature_count=self.in_size
        )
        if queries.dtype == jnp.bool_:
            raise TypeError("DiffusionMapModel queries must have a numeric dtype.")
        if jnp.issubdtype(queries.dtype, jnp.complexfloating) and not jnp.issubdtype(
            self.training_points.dtype, jnp.complexfloating
        ):
            raise TypeError(
                "DiffusionMapModel fitted on real features refuses complex queries; "
                f"got {queries.dtype!r}."
            )
        if queries.dtype != self.training_points.dtype:
            queries = queries.astype(self.training_points.dtype)

        cases = _case_count(self.case_shape)
        train = self.training_points.reshape((cases,) + self.training_points.shape[-2:])
        active = self.training_mask.reshape((cases, self.training_mask.shape[-1]))
        feat_mask = self.feature_mask.reshape((cases, self.in_size))
        density = self.density.reshape((cases, self.density.shape[-1]))
        evals = self.eigenvalues.reshape((cases, self.out_size))
        embedding = self.embedding.reshape((cases,) + self.embedding.shape[-2:])
        real_dtype = self.training_points.real.dtype
        zero_real = jnp.asarray(0.0, dtype=real_dtype)
        eps_arr = jnp.asarray(self.eigenvector_eps, dtype=real_dtype)
        zero_x = jnp.zeros((), dtype=self.training_points.dtype)

        def transform_one(
            query: Array,
            train_: Array,
            active_: Array,
            feat_mask_: Array,
            density_: Array,
            evals_: Array,
            embedding_: Array,
        ) -> Array:
            q_masked = jnp.where(feat_mask_[None, :], query, zero_x)
            d2 = _pairwise_sqdist(q_masked, train_)
            denom = jnp.where(
                evals_ >= zero_real,
                jnp.maximum(evals_, eps_arr),
                jnp.minimum(evals_, -eps_arr),
            )
            if self.n_neighbors is None:
                valid = jnp.broadcast_to(active_[None, :], d2.shape)
                q_ref = jnp.broadcast_to(density_[None, :], d2.shape)
                p = _nystrom_row_weights(
                    d2,
                    valid,
                    q_ref,
                    bandwidth=self.bandwidth,
                    alpha=self.alpha,
                )
                projected = ein.contract("qn,nm->qm", p, embedding_)
                return projected / denom[None, :]

            ranked = jnp.where(
                active_[None, :], d2, jnp.asarray(jnp.inf, dtype=real_dtype)
            )
            _neg, indices = jax.lax.top_k(-ranked, self.n_neighbors)
            indices = jax.lax.stop_gradient(indices.astype(jnp.int32))
            selected_d2 = jnp.take_along_axis(d2, indices, axis=-1)
            selected_valid = active_[indices]
            selected_q = density_[indices]
            p = _nystrom_row_weights(
                selected_d2,
                selected_valid,
                selected_q,
                bandwidth=self.bandwidth,
                alpha=self.alpha,
            )
            projected = ein.contract("qk,qkm->qm", p, embedding_[indices])
            return projected / denom[None, :]

        result = jax.vmap(transform_one)(
            queries, train, active, feat_mask, density, evals, embedding
        )
        return _restore_queries(
            result,
            case_shape=self.case_shape,
            query_shape=query_shape,
            output_shape=(self.out_size,),
        )


def _diffusion_fit_contract(model: DiffusionMapModel, /) -> DerivativeContract:
    fit_conditions = (
        ("retained diffusion eigenspaces are simple",)
        if model.n_neighbors is None
        else (
            "k-NN topology is held fixed",
            "retained diffusion eigenspaces are simple",
        )
    )
    nondiff = (
        ("valid", "status")
        if model.n_neighbors is None
        else ("connectivity", "valid", "status")
    )
    return prediction_fit_contract(
        model._prediction_contract(),
        (
            SurfaceDerivative(DerivativeSurface.FIT_FEATURES, GradientLevel.CONDITIONAL),
            SurfaceDerivative(
                DerivativeSurface.FIT_HYPERPARAMETERS, GradientLevel.CONDITIONAL
            ),
        ),
        route=DerivativeRoute.SPECTRAL,
        nondifferentiable_outputs=nondiff,
        conditions=fit_conditions,
    )


@final
class DiffusionMapRecipe(AbstractRecipe):
    """Coifman-Lafon diffusion maps with smooth or k-NN heat kernels."""

    n_components: int = eqx.field(static=True)
    bandwidth: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    diffusion_time: float = eqx.field(static=True)
    n_neighbors: int | None = eqx.field(static=True)
    eigenvector_eps: float = eqx.field(static=True)

    def __init__(
        self,
        n_components: int = 2,
        *,
        bandwidth: float = 1.0,
        alpha: float = 1.0,
        diffusion_time: float = 1.0,
        n_neighbors: int | None = None,
        eigenvector_eps: float = 1e-12,
    ) -> None:
        n_comp = positive_integer(n_components, "n_components")
        bw = _require_positive_float(bandwidth, "bandwidth")
        alpha_val = _require_unit_interval_float(alpha, "alpha")
        t_val = _require_nonnegative_float(diffusion_time, "diffusion_time")
        k_val = (
            None if n_neighbors is None else positive_integer(n_neighbors, "n_neighbors")
        )
        eps_val = _require_positive_float(eigenvector_eps, "eigenvector_eps")

        self.n_components = n_comp
        self.bandwidth = bw
        self.alpha = alpha_val
        self.diffusion_time = t_val
        self.n_neighbors = k_val
        self.eigenvector_eps = eps_val

    def fit_batch(self, batch: MLBatch, /, *, key: Any = None) -> FitResult:
        del key
        n = batch.sample_count
        if self.n_components >= n:
            raise ValueError("DiffusionMap requires n_components < samples.")
        if self.n_neighbors is not None and self.n_neighbors >= n:
            raise ValueError("DiffusionMap requires n_neighbors < samples.")

        x, active, column_mask, inputs_finite, active_feature_count = (
            _prepare_manifold_batch(batch, require_real=False)
        )
        cases = _case_count(batch.case_shape)
        flat_x = x.reshape((cases, n, batch.feature_count))
        flat_active = active.reshape((cases, n))

        if self.n_neighbors is not None:
            graph = build_neighbor_graph(x, active, n_neighbors=self.n_neighbors)
            flat_adj = graph.adjacency.reshape((cases, n, n))
            density, degree, eigenvalues, eigenvectors, embedding = jax.vmap(
                lambda x_, a_, adj_: _diffusion_map_one(
                    x_,
                    a_,
                    adj_,
                    n_components=self.n_components,
                    bandwidth=self.bandwidth,
                    alpha=self.alpha,
                    diffusion_time=self.diffusion_time,
                )
            )(flat_x, flat_active, flat_adj)
            components, min_degree, max_degree = (
                graph.components,
                graph.minimum_degree,
                graph.maximum_degree,
            )
            connected: Array | None = components == 1
        else:
            density, degree, eigenvalues, eigenvectors, embedding = jax.vmap(
                lambda x_, a_: _diffusion_map_one(
                    x_,
                    a_,
                    None,
                    n_components=self.n_components,
                    bandwidth=self.bandwidth,
                    alpha=self.alpha,
                    diffusion_time=self.diffusion_time,
                )
            )(flat_x, flat_active)
            effective_raw = jnp.sum(active, axis=-1, dtype=jnp.int32)
            components = jnp.where(effective_raw > 0, 1, 0).astype(jnp.int32)
            full_deg = jnp.maximum(effective_raw - 1, 0).astype(jnp.int32)
            min_degree, max_degree, connected = full_deg, full_deg, None

        density = density.reshape(batch.case_shape + (n,))
        degree = degree.reshape(batch.case_shape + (n,))
        eigenvalues = eigenvalues.reshape(batch.case_shape + (self.n_components,))
        eigenvectors = eigenvectors.reshape(batch.case_shape + (n, self.n_components))
        embedding = embedding.reshape(batch.case_shape + (n, self.n_components))

        effective = jnp.sum(active, axis=-1)
        output_finite = (
            jnp.all(jnp.isfinite(embedding), axis=(-2, -1))
            & jnp.all(jnp.isfinite(eigenvalues), axis=-1)
            & jnp.all(jnp.isfinite(density), axis=-1)
            & jnp.all(jnp.isfinite(degree), axis=-1)
        )
        finite = inputs_finite & output_finite
        min_required = (
            self.n_components + 1
            if self.n_neighbors is None
            else max(self.n_neighbors + 1, self.n_components + 1)
        )
        enough = (effective >= min_required) & (active_feature_count >= 1)
        valid = finite & enough if connected is None else finite & enough & connected
        status = _fit_status(finite, enough, connected)

        diagnostics = ManifoldDiagnostics(
            valid=valid,
            status=status,
            objective=jnp.sum(eigenvalues, axis=-1),
            iterations=1,
            effective_samples=effective,
            residual=jnp.asarray(1.0, dtype=eigenvalues.dtype)
            - jnp.min(eigenvalues, axis=-1),
            eigenvalues=eigenvalues,
            connected_components=components,
            minimum_degree=min_degree,
            maximum_degree=max_degree,
            converged=jnp.ones(batch.case_shape, dtype=jnp.bool_),
            method="diffusion-map",
        )
        model = DiffusionMapModel(
            x,
            active,
            column_mask,
            density,
            degree,
            eigenvalues,
            eigenvectors,
            embedding,
            bandwidth=self.bandwidth,
            alpha=self.alpha,
            diffusion_time=self.diffusion_time,
            n_neighbors=self.n_neighbors,
            eigenvector_eps=self.eigenvector_eps,
            case_shape=batch.case_shape,
        )
        return FitResult(
            model,
            diagnostics,
            valid=valid,
            status=status,
            method="diffusion-map",
            derivative_contract=_diffusion_fit_contract(model),
        )


def _canonicalize_frame_signs(frames: Array, /) -> Array:
    """Orient each tangent frame column so its largest-magnitude entry is nonnegative."""
    pivot_indices = jnp.argmax(jnp.abs(frames), axis=1, keepdims=True)
    pivots = jnp.take_along_axis(frames, pivot_indices, axis=1)
    one = jnp.asarray(1.0, dtype=frames.dtype)
    zero = jnp.asarray(0.0, dtype=frames.dtype)
    signs = jnp.where(pivots < zero, -one, one)
    return frames * signs


def _masked_local_tangent_frames(
    x: Array,
    d2: Array,
    active: Array,
    *,
    intrinsic_dim: int,
    n_neighbors: int,
    bandwidth: float,
) -> tuple[Array, Array]:
    """Estimate masked Gaussian-weighted local PCA tangent frames and validity."""
    n, d = x.shape
    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    four_h = jnp.asarray(4.0 * bandwidth, dtype=dtype)
    diag = jnp.eye(n, dtype=jnp.bool_)

    eligible = active[:, None] & active[None, :] & ~diag
    d2_ranked = jnp.where(eligible, d2, jnp.asarray(jnp.inf, dtype=dtype))
    neighbor_idx = jax.lax.stop_gradient(
        jnp.argsort(d2_ranked, axis=1, stable=True)[:, :n_neighbors].astype(jnp.int32)
    )
    ranked_selected = jnp.take_along_axis(d2_ranked, neighbor_idx, axis=1)
    neighbor_valid = (
        active[:, None] & active[neighbor_idx] & jnp.isfinite(ranked_selected)
    )
    neighbor_d2 = jnp.where(
        neighbor_valid, jnp.take_along_axis(d2, neighbor_idx, axis=1), zero
    )
    displacements = jnp.where(
        neighbor_valid[..., None], x[neighbor_idx] - x[:, None, :], zero
    )
    weights = jnp.where(neighbor_valid, jnp.exp(-neighbor_d2 / four_h), zero)
    weighted = jnp.swapaxes(displacements * jnp.sqrt(weights)[..., None], -1, -2)

    width = weighted.shape[-1]
    if width < d:
        pad = jnp.zeros((n, d, d - width), dtype=dtype)
        matrix = jnp.concatenate((weighted, pad), axis=-1)
    else:
        matrix = weighted

    # Substitute a non-degenerate diagonal on inactive nodes so SVD backward stays finite.
    fallback_diag = jnp.diag(jnp.arange(1, d + 1, dtype=dtype))
    if matrix.shape[-1] > d:
        fallback = jnp.concatenate(
            (fallback_diag, jnp.zeros((d, matrix.shape[-1] - d), dtype=dtype)),
            axis=-1,
        )
    else:
        fallback = fallback_diag
    safe_matrix = jnp.where(active[:, None, None], matrix, fallback[None, :, :])

    def node_svd(mat: Array, /) -> tuple[Array, Array]:
        # Fixed-shape masked (n, D, max(k, D)) local PCA inside vmap uses
        # jnp.linalg.svd directly with the inactive-node diagonal fallback above.
        left, singular, _vt = jnp.linalg.svd(mat, full_matrices=False)
        return left, singular

    left_vectors, singular = jax.vmap(node_svd)(safe_matrix)
    frames = _canonicalize_frame_signs(left_vectors[:, :, :intrinsic_dim])
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    rel_tol = jnp.asarray(
        max(1e-12, 100.0 * float(jnp.finfo(dtype).eps)),
        dtype=dtype,
    )
    node_valid = (singular[:, 0] > tiny) & (
        singular[:, intrinsic_dim - 1] > rel_tol * singular[:, 0]
    )
    frames_valid = jnp.all(~active | node_valid)
    return jnp.where(active[:, None, None], frames, zero), frames_valid


def _connection_laplacian_dense(
    x: Array,
    active: Array,
    indices: Array,
    adjacency: Array,
    *,
    intrinsic_dim: int,
    bandwidth: float,
    alpha: float,
    frame_mode: ConnectionFrameMode,
    enforce_so: bool,
) -> tuple[Array, Array | None, Array, Array]:
    """Assemble symmetric normalized connection Laplacian, frames, and validity."""
    n = active.shape[0]
    m = intrinsic_dim
    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    tol = jnp.asarray(_DEGREE_TOLERANCE, dtype=dtype)
    four_h = jnp.asarray(4.0 * bandwidth, dtype=dtype)

    d2 = _pairwise_sqdist(x, x)
    diag = jnp.eye(n, dtype=jnp.bool_)
    d2 = jnp.where(diag, zero, half * (d2 + d2.T))

    pair_active = active[:, None] & active[None, :]
    edge_mask = adjacency & pair_active & ~diag
    raw_w = jnp.where(edge_mask, jnp.exp(-jnp.where(edge_mask, d2, zero) / four_h), zero)
    density = jnp.where(active, one + jnp.sum(raw_w, axis=-1), zero)
    if alpha > 0.0:
        safe_q = jnp.where(active, jnp.maximum(density, tiny), one)
        q_inv_alpha = jnp.where(
            active, jnp.power(safe_q, jnp.asarray(-alpha, dtype=dtype)), zero
        )
        w_alpha = q_inv_alpha[:, None] * raw_w * q_inv_alpha[None, :]
    else:
        w_alpha = raw_w
    w_alpha = half * (w_alpha + w_alpha.T)

    deg = jnp.sum(w_alpha, axis=-1)
    deg_pos = active & (deg > tol)
    degree_positive = jnp.all(~active | deg_pos)
    inv_sqrt_deg = jnp.where(deg_pos, jax.lax.rsqrt(jnp.where(deg_pos, deg, one)), zero)
    w_norm = inv_sqrt_deg[:, None] * w_alpha * inv_sqrt_deg[None, :]

    k = indices.shape[-1]
    s_raw = jnp.repeat(jnp.arange(n, dtype=jnp.int32), k)
    r_raw = indices.reshape((-1,))
    u = jnp.minimum(s_raw, r_raw)
    v = jnp.maximum(s_raw, r_raw)
    valid_edge = (u < v) & edge_mask[u, v]
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    u_safe = jnp.where(valid_edge, u, zero_i)
    v_safe = jnp.where(valid_edge, v, zero_i)

    eye_m = jnp.eye(m, dtype=dtype)
    match frame_mode:
        case "local_pca":
            frames: Array | None
            frames, frames_valid = _masked_local_tangent_frames(
                x,
                d2,
                active,
                intrinsic_dim=m,
                n_neighbors=k,
                bandwidth=bandwidth,
            )
            # Canonical edge (u, v) needs transport O_{v -> u} acting on x_v in T_u M.
            transports = procrustes_edge_transports(
                frames, v_safe, u_safe, enforce_so=enforce_so
            ).transports
        case "identity":
            frames = None
            frames_valid = jnp.asarray(True, dtype=jnp.bool_)
            transports = jnp.broadcast_to(eye_m[None, :, :], (u_safe.shape[0], m, m))
        case _:
            assert_never(frame_mode)

    off_diag = jnp.where(
        valid_edge[:, None, None],
        -w_norm[u_safe, v_safe][:, None, None] * transports,
        zero,
    )
    blocks = jnp.zeros((n, n, m, m), dtype=dtype)
    blocks = blocks.at[u_safe, v_safe].set(off_diag)
    blocks = blocks.at[v_safe, u_safe].set(jnp.swapaxes(off_diag, -1, -2))

    # Shift inactive or zero-degree node diagonals to 3.0 > 2.0 so they never
    # contaminate the bottom eigensections of L_sym (whose active spectrum lies in [0, 2]).
    diag_scale = jnp.where(deg_pos, one, three)
    idx_n = jnp.arange(n, dtype=jnp.int32)
    blocks = blocks.at[idx_n, idx_n].set(diag_scale[:, None, None] * eye_m[None, :, :])

    l_sym = jnp.transpose(blocks, (0, 2, 1, 3)).reshape((n * m, n * m))
    return half * (l_sym + l_sym.T), frames, degree_positive, frames_valid


def _connection_spectral_dense_one(
    x: Array,
    active: Array,
    indices: Array,
    adjacency: Array,
    *,
    n_components: int,
    intrinsic_dim: int,
    bandwidth: float,
    alpha: float,
    frame_mode: ConnectionFrameMode,
    enforce_so: bool,
    diffusion_time: float,
) -> tuple[Array, Array, Array | None, Array, Array, Array, Array]:
    """Compute dense connection-Laplacian eigensections and fiber norms for one case."""
    n = active.shape[0]
    m = intrinsic_dim
    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)

    l_sym, frames, degree_positive, frames_valid = _connection_laplacian_dense(
        x,
        active,
        indices,
        adjacency,
        intrinsic_dim=m,
        bandwidth=bandwidth,
        alpha=alpha,
        frame_mode=frame_mode,
        enforce_so=enforce_so,
    )
    _all_evals, all_vecs = _stable_hermitian_eigh(l_sym)
    vecs = _canonicalize_columns(all_vecs[:, :n_components])
    eigenvalues = ein.contract("ik,ij,jk->k", vecs, l_sym, vecs)

    residual_vecs = l_sym @ vecs - vecs * eigenvalues[None, :]
    residual = jnp.max(
        jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(residual_vecs), axis=0), zero))
    )

    phi = jnp.swapaxes(vecs.reshape((n, m, n_components)), -1, -2)
    if diffusion_time > 0.0:
        scales = jnp.exp(
            -jnp.asarray(diffusion_time, dtype=dtype) * jnp.maximum(eigenvalues, zero)
        )
    else:
        scales = jnp.ones_like(eigenvalues)
    embedding = jnp.where(active[:, None, None], phi * scales[None, :, None], zero)
    invariant_embedding = _safe_fiber_norm(embedding)
    return (
        embedding,
        invariant_embedding,
        frames,
        eigenvalues,
        residual,
        degree_positive,
        frames_valid,
    )


def _host_graph_connectivity(
    num_nodes: int,
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    /,
) -> tuple[int, int, int]:
    """Compute connected components and min/max degrees in O(N + E) on host."""
    if num_nodes == 0:
        return 0, 0, 0
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in zip(senders_np.tolist(), receivers_np.tolist(), strict=True):
        if u != v:
            adj[u].append(v)
    degrees = [len(neighbors) for neighbors in adj]
    visited = [False] * num_nodes
    components = 0
    for start in range(num_nodes):
        if visited[start]:
            continue
        components += 1
        queue: deque[int] = deque((start,))
        visited[start] = True
        while queue:
            node = queue.popleft()
            for nxt in adj[node]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
    return components, min(degrees), max(degrees)


class _ConnectionCaseResult(NamedTuple):
    embedding: Array
    invariant_embedding: Array
    frames: Array | None
    eigenvalues: Array
    residual: Array
    components: Array
    min_degree: Array
    max_degree: Array
    converged: Array
    iterations: Array
    degree_positive: Array
    frames_valid: Array


def _build_large_connection_operator(
    active_pts: Array,
    *,
    intrinsic_dim: int,
    n_neighbors: int,
    bandwidth: float,
    alpha: float,
    frame_mode: ConnectionFrameMode,
    enforce_so: bool,
) -> tuple[SheafLaplacianOperator, Array | None, int, int, int, Array, Array]:
    """Build matrix-free symmetric normalized ``SheafLaplacianOperator`` on active nodes."""
    hk = manifold_heat_kernel_graph(
        active_pts,
        bandwidth=bandwidth,
        connectivity="knn",
        k=n_neighbors,
        symmetrization="union",
        alpha=alpha,
    )
    senders_all = hk.graph.senders
    receivers_all = hk.graph.receivers
    if senders_all is None or receivers_all is None:
        raise ValueError("Heat-kernel graph did not emit edge indices.")
    edge_weights = None if hk.graph.edges is None else hk.graph.edges.get("weight")
    if edge_weights is None:
        raise ValueError("Heat-kernel graph did not emit edge weights.")
    edge_rel = EdgeRelation(
        senders_all,
        receivers_all,
        source_size=active_pts.shape[0],
        target_size=active_pts.shape[0],
    )
    active_weighted_deg = route_reduce(edge_rel, edge_weights)
    degree_positive = jnp.all(
        active_weighted_deg
        > jnp.asarray(_DEGREE_TOLERANCE, dtype=active_weighted_deg.dtype)
    )
    comp_val, min_deg_val, max_deg_val = _host_graph_connectivity(
        active_pts.shape[0],
        np.asarray(jax.device_get(senders_all), dtype=np.int32),
        np.asarray(jax.device_get(receivers_all), dtype=np.int32),
    )

    fwd = senders_all < receivers_all
    u = senders_all[fwd]
    v = receivers_all[fwd]
    match frame_mode:
        case "local_pca":
            frame_res = estimate_local_tangent_frames(
                active_pts, intrinsic_dim, k=n_neighbors, bandwidth=bandwidth
            )
            trans_ev = procrustes_edge_transports(
                frame_res.frames, v, u, enforce_so=enforce_so
            )
            transport: AbstractEdgeTransport = FixedMatrixEdgeTransport(
                trans_ev.transports, is_unitary=True, verify_unitary=False
            )
            active_frames: Array | None = frame_res.frames
            frames_valid = jnp.all(frame_res.valid)
        case "identity":
            transport = IdentityEdgeTransport(
                num_edges=u.shape[0], fiber_dim=intrinsic_dim
            )
            active_frames = None
            frames_valid = jnp.asarray(True, dtype=jnp.bool_)
        case _:
            assert_never(frame_mode)

    operator = SheafLaplacianOperator(
        hk.graph,
        transport,
        fiber_dim=intrinsic_dim,
        edge_weight_key="weight",
        edge_semantics="reciprocal",
        normalization="symmetric",
        degree_tolerance=_DEGREE_TOLERANCE,
        dtype=active_pts.dtype,
    )
    return (
        operator,
        active_frames,
        comp_val,
        min_deg_val,
        max_deg_val,
        degree_positive,
        frames_valid,
    )


def _connection_spectral_large_case(
    x_case: Array,
    active_case: Array,
    *,
    n_components: int,
    intrinsic_dim: int,
    n_neighbors: int,
    bandwidth: float,
    alpha: float,
    frame_mode: ConnectionFrameMode,
    enforce_so: bool,
    diffusion_time: float,
    min_samples: int,
) -> _ConnectionCaseResult:
    """Solve large (n*m > 1024) connection Laplacian via matrix-free LOBPCG."""
    if isinstance(x_case, jcore.Tracer) or isinstance(active_case, jcore.Tracer):
        raise TypeError(
            "Matrix-free connection spectral embedding for n * intrinsic_dim > "
            f"{_DENSE_CONNECTION_THRESHOLD} requires concrete arrays."
        )
    n, d = x_case.shape
    m = intrinsic_dim
    dtype = x_case.dtype
    zero = jnp.asarray(0.0, dtype=dtype)

    active_np = np.asarray(jax.device_get(active_case), dtype=np.bool_)
    active_idx_np = np.flatnonzero(active_np).astype(np.int32)
    n_act = active_idx_np.size

    empty_embedding = jnp.zeros((n, n_components, m), dtype=dtype)
    empty_invariant = jnp.zeros((n, n_components), dtype=dtype)
    empty_frames = (
        jnp.zeros((n, d, m), dtype=dtype) if frame_mode == "local_pca" else None
    )
    empty_evals = jnp.zeros((n_components,), dtype=dtype)
    if n_act < min_samples:
        return _ConnectionCaseResult(
            embedding=empty_embedding,
            invariant_embedding=empty_invariant,
            frames=empty_frames,
            eigenvalues=empty_evals,
            residual=jnp.asarray(0.0, dtype=dtype),
            components=jnp.asarray(0, dtype=jnp.int32),
            min_degree=jnp.asarray(0, dtype=jnp.int32),
            max_degree=jnp.asarray(0, dtype=jnp.int32),
            converged=jnp.asarray(True, dtype=jnp.bool_),
            iterations=jnp.asarray(0, dtype=jnp.int32),
            degree_positive=jnp.asarray(True, dtype=jnp.bool_),
            frames_valid=jnp.asarray(True, dtype=jnp.bool_),
        )

    active_idx = jnp.asarray(active_idx_np, dtype=jnp.int32)
    (
        operator,
        active_frames,
        comp_val,
        min_deg_val,
        max_deg_val,
        degree_positive,
        frames_valid,
    ) = _build_large_connection_operator(
        x_case[active_idx],
        intrinsic_dim=m,
        n_neighbors=n_neighbors,
        bandwidth=bandwidth,
        alpha=alpha,
        frame_mode=frame_mode,
        enforce_so=enforce_so,
    )
    full_frames: Array | None = (
        None
        if active_frames is None or empty_frames is None
        else empty_frames.at[active_idx].set(active_frames)
    )
    eps = float(jnp.finfo(dtype).eps)
    tolerance = EigenTolerancePolicy(
        relative=max(1e-6, 100.0 * eps),
        absolute=max(1e-8, 50.0 * eps),
        orthogonality=max(1e-6, 100.0 * eps),
    )
    eigen_result = eigensolve(
        Eigenproblem(operator),
        policy=EigenSolvePolicy(
            LOBPCG(),
            count=n_components,
            which="smallest-algebraic",
            max_steps=400,
            tolerance=tolerance,
            failure=FailurePolicy("status"),
        ),
    )
    evals = eigen_result.eigenvalues.astype(dtype)
    vecs_raw = jnp.asarray(eigen_result.eigenvectors, dtype=dtype)
    vecs_flat = _canonicalize_columns(vecs_raw.reshape((n_act * m, n_components)))
    phi_active = jnp.swapaxes(vecs_flat.reshape((n_act, m, n_components)), -1, -2)

    scales = (
        jnp.exp(-jnp.asarray(diffusion_time, dtype=dtype) * jnp.maximum(evals, zero))
        if diffusion_time > 0.0
        else jnp.ones_like(evals)
    )
    embedding = empty_embedding.at[active_idx].set(phi_active * scales[None, :, None])
    invariant_embedding = _safe_fiber_norm(embedding)
    residual = jnp.max(eigen_result.residual_norms).astype(dtype)
    converged = (eigen_result.status == int(EigenSolveStatus.SUCCESS)).astype(jnp.bool_)
    return _ConnectionCaseResult(
        embedding=embedding,
        invariant_embedding=invariant_embedding,
        frames=full_frames,
        eigenvalues=evals,
        residual=residual,
        components=jnp.asarray(comp_val, dtype=jnp.int32),
        min_degree=jnp.asarray(min_deg_val, dtype=jnp.int32),
        max_degree=jnp.asarray(max_deg_val, dtype=jnp.int32),
        converged=converged,
        iterations=eigen_result.iterations.astype(jnp.int32),
        degree_positive=degree_positive,
        frames_valid=frames_valid,
    )


def _empty_connection_cases(
    *,
    case_shape: tuple[int, ...],
    n: int,
    d: int,
    n_components: int,
    intrinsic_dim: int,
    frame_mode: ConnectionFrameMode,
    dtype: jnp.dtype,
) -> _ConnectionCaseResult:
    """Return zero-length connection-spectral outputs when ``case_shape`` is empty."""
    return _ConnectionCaseResult(
        embedding=jnp.zeros((0, n, n_components, intrinsic_dim), dtype=dtype),
        invariant_embedding=jnp.zeros((0, n, n_components), dtype=dtype),
        frames=(
            None
            if frame_mode == "identity"
            else jnp.zeros((0, n, d, intrinsic_dim), dtype=dtype)
        ),
        eigenvalues=jnp.zeros((0, n_components), dtype=dtype),
        residual=jnp.zeros((0,), dtype=dtype),
        components=jnp.zeros(case_shape, dtype=jnp.int32),
        min_degree=jnp.zeros(case_shape, dtype=jnp.int32),
        max_degree=jnp.zeros(case_shape, dtype=jnp.int32),
        converged=jnp.ones(case_shape, dtype=jnp.bool_),
        iterations=jnp.zeros(case_shape, dtype=jnp.int32),
        degree_positive=jnp.ones(case_shape, dtype=jnp.bool_),
        frames_valid=jnp.ones(case_shape, dtype=jnp.bool_),
    )


def _stack_connection_cases(
    results: list[_ConnectionCaseResult],
    *,
    case_shape: tuple[int, ...],
    frame_mode: ConnectionFrameMode,
) -> _ConnectionCaseResult:
    """Stack non-empty per-case LOBPCG results into ``case_shape`` outputs."""
    frames_out = (
        None
        if frame_mode == "identity"
        else jnp.stack(
            [item.frames for item in results if item.frames is not None], axis=0
        )
    )
    return _ConnectionCaseResult(
        embedding=jnp.stack([item.embedding for item in results], axis=0),
        invariant_embedding=jnp.stack(
            [item.invariant_embedding for item in results], axis=0
        ),
        frames=frames_out,
        eigenvalues=jnp.stack([item.eigenvalues for item in results], axis=0),
        residual=jnp.stack([item.residual for item in results], axis=0),
        components=jnp.stack([item.components for item in results], axis=0).reshape(
            case_shape
        ),
        min_degree=jnp.stack([item.min_degree for item in results], axis=0).reshape(
            case_shape
        ),
        max_degree=jnp.stack([item.max_degree for item in results], axis=0).reshape(
            case_shape
        ),
        converged=jnp.stack([item.converged for item in results], axis=0).reshape(
            case_shape
        ),
        iterations=jnp.stack([item.iterations for item in results], axis=0).reshape(
            case_shape
        ),
        degree_positive=jnp.stack(
            [item.degree_positive for item in results], axis=0
        ).reshape(case_shape),
        frames_valid=jnp.stack([item.frames_valid for item in results], axis=0).reshape(
            case_shape
        ),
    )


def _solve_connection_cases(
    x: Array,
    active: Array,
    *,
    case_shape: tuple[int, ...],
    n_components: int,
    intrinsic_dim: int,
    n_neighbors: int,
    bandwidth: float,
    alpha: float,
    frame_mode: ConnectionFrameMode,
    enforce_so: bool,
    diffusion_time: float,
    min_samples: int,
) -> _ConnectionCaseResult:
    """Dispatch dense ``eigh`` or matrix-free LOBPCG across flattened cases."""
    cases = _case_count(case_shape)
    n, d = x.shape[-2], x.shape[-1]
    flat_x = x.reshape((cases, n, d))
    flat_active = active.reshape((cases, n))

    if n * intrinsic_dim <= _DENSE_CONNECTION_THRESHOLD:
        graph = build_neighbor_graph(x, active, n_neighbors=n_neighbors)
        flat_indices = graph.relation.source_indices.reshape((cases, n, n_neighbors))
        flat_adj = graph.adjacency.reshape((cases, n, n))
        (
            embedding,
            invariant_embedding,
            frames,
            eigenvalues,
            residual,
            degree_positive,
            frames_valid,
        ) = jax.vmap(
            lambda x_, a_, idx_, adj_: _connection_spectral_dense_one(
                x_,
                a_,
                idx_,
                adj_,
                n_components=n_components,
                intrinsic_dim=intrinsic_dim,
                bandwidth=bandwidth,
                alpha=alpha,
                frame_mode=frame_mode,
                enforce_so=enforce_so,
                diffusion_time=diffusion_time,
            )
        )(flat_x, flat_active, flat_indices, flat_adj)
        return _ConnectionCaseResult(
            embedding=embedding,
            invariant_embedding=invariant_embedding,
            frames=frames,
            eigenvalues=eigenvalues,
            residual=residual,
            components=graph.components,
            min_degree=graph.minimum_degree,
            max_degree=graph.maximum_degree,
            converged=jnp.ones(case_shape, dtype=jnp.bool_),
            iterations=jnp.ones(case_shape, dtype=jnp.int32),
            degree_positive=degree_positive.reshape(case_shape),
            frames_valid=frames_valid.reshape(case_shape),
        )

    if cases == 0:
        return _empty_connection_cases(
            case_shape=case_shape,
            n=n,
            d=d,
            n_components=n_components,
            intrinsic_dim=intrinsic_dim,
            frame_mode=frame_mode,
            dtype=x.dtype,
        )

    # Matrix-free LOBPCG solves one unbatched linear operator at a time, so iterate
    # over the statically bounded flattened case count on host.
    results = [
        _connection_spectral_large_case(
            flat_x[idx],
            flat_active[idx],
            n_components=n_components,
            intrinsic_dim=intrinsic_dim,
            n_neighbors=n_neighbors,
            bandwidth=bandwidth,
            alpha=alpha,
            frame_mode=frame_mode,
            enforce_so=enforce_so,
            diffusion_time=diffusion_time,
            min_samples=min_samples,
        )
        for idx in range(cases)
    ]
    return _stack_connection_cases(results, case_shape=case_shape, frame_mode=frame_mode)


@final
class ConnectionSpectralEmbeddingModel(AbstractFittedModel):
    """Transductive connection-Laplacian and vector diffusion map embedding."""

    training_points: Array = fixed_field()
    training_mask: Array = fixed_field()
    feature_mask: Array = fixed_field()
    embedding: Array = fixed_field()
    invariant_embedding: Array = fixed_field()
    frames: Array | None = fixed_field()
    eigenvalues: Array = fixed_field()
    intrinsic_dim: int = eqx.field(static=True)
    bandwidth: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    n_neighbors: int = eqx.field(static=True)
    frame_mode: ConnectionFrameMode = eqx.field(static=True)
    enforce_so: bool = eqx.field(static=True)
    diffusion_time: float = eqx.field(static=True)
    case_shape: tuple[int, ...] = eqx.field(static=True)
    in_size: int = eqx.field(static=True)
    out_size: tuple[int, int] = eqx.field(static=True)
    _input_binding: ClassVar[ModelBinding] = _BLOCKWISE_BINDING

    def __init__(
        self,
        training_points: ArrayLike,
        training_mask: ArrayLike,
        feature_mask: ArrayLike,
        embedding: ArrayLike,
        invariant_embedding: ArrayLike,
        frames: ArrayLike | None,
        eigenvalues: ArrayLike,
        *,
        intrinsic_dim: int,
        bandwidth: float,
        alpha: float,
        n_neighbors: int,
        frame_mode: ConnectionFrameMode,
        enforce_so: bool,
        diffusion_time: float,
        case_shape: tuple[int, ...],
    ) -> None:
        if not isinstance(enforce_so, bool):
            raise TypeError("enforce_so must be a bool.")
        mode = parse(frame_mode, ConnectionFrameMode, "frame_mode")
        m_val = positive_integer(intrinsic_dim, "intrinsic_dim")
        bw = _require_positive_float(bandwidth, "bandwidth")
        alpha_val = _require_unit_interval_float(alpha, "alpha")
        k_val = positive_integer(n_neighbors, "n_neighbors")
        t_val = _require_nonnegative_float(diffusion_time, "diffusion_time")
        cases = tuple(case_shape)
        points = jnp.asarray(training_points)
        mask = jnp.asarray(training_mask, dtype=jnp.bool_)
        feat_mask = jnp.asarray(feature_mask, dtype=jnp.bool_)
        emb = jnp.asarray(embedding)
        inv_emb = jnp.asarray(invariant_embedding)
        frames_arr = None if frames is None else jnp.asarray(frames)
        evals = jnp.asarray(eigenvalues)

        self.training_points = points
        self.training_mask = mask
        self.feature_mask = feat_mask
        self.embedding = emb
        self.invariant_embedding = inv_emb
        self.frames = frames_arr
        self.eigenvalues = evals
        self.intrinsic_dim = m_val
        self.bandwidth = bw
        self.alpha = alpha_val
        self.n_neighbors = k_val
        self.frame_mode = mode
        self.enforce_so = enforce_so
        self.diffusion_time = t_val
        self.case_shape = cases
        self.in_size = points.shape[-1]
        self.out_size = (emb.shape[-2], emb.shape[-1])

    def _prediction_contract(self) -> DerivativeContract:
        return _TRANSDUCTIVE_CONTRACT

    def __call__(self, x: Any, /, *, key: Any = None) -> NoReturn:
        del x, key
        raise ValueError(
            "ConnectionSpectralEmbeddingModel is transductive; out-of-sample "
            "evaluation is undefined without query tangent frames."
        )


def _connection_fit_contract(
    model: ConnectionSpectralEmbeddingModel, /
) -> DerivativeContract:
    return prediction_fit_contract(
        model._prediction_contract(),
        (
            SurfaceDerivative(DerivativeSurface.FIT_FEATURES, GradientLevel.CONDITIONAL),
            SurfaceDerivative(
                DerivativeSurface.FIT_HYPERPARAMETERS, GradientLevel.CONDITIONAL
            ),
        ),
        route=DerivativeRoute.SPECTRAL,
        nondifferentiable_outputs=(
            "neighbor_indices",
            "connectivity",
            "valid",
            "status",
        ),
        conditions=(
            "k-NN topology is held fixed",
            "retained connection eigenspaces are simple",
            "connection spectral embedding is transductive only",
        ),
    )


@final
class ConnectionSpectralEmbeddingRecipe(AbstractRecipe):
    """Singer-Wu connection Laplacian and vector diffusion map spectral embedding."""

    n_components: int = eqx.field(static=True)
    intrinsic_dim: int | None = eqx.field(static=True)
    bandwidth: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    n_neighbors: int = eqx.field(static=True)
    frame_mode: ConnectionFrameMode = eqx.field(static=True)
    enforce_so: bool = eqx.field(static=True)
    diffusion_time: float = eqx.field(static=True)

    def __init__(
        self,
        n_components: int = 2,
        *,
        intrinsic_dim: int | None = None,
        bandwidth: float = 1.0,
        alpha: float = 1.0,
        n_neighbors: int = 8,
        frame_mode: ConnectionFrameMode = "local_pca",
        enforce_so: bool = False,
        diffusion_time: float = 0.0,
    ) -> None:
        if not isinstance(enforce_so, bool):
            raise TypeError("enforce_so must be a bool.")
        n_comp = positive_integer(n_components, "n_components")
        m_val = (
            None
            if intrinsic_dim is None
            else positive_integer(intrinsic_dim, "intrinsic_dim")
        )
        bw = _require_positive_float(bandwidth, "bandwidth")
        alpha_val = _require_unit_interval_float(alpha, "alpha")
        k_val = positive_integer(n_neighbors, "n_neighbors")
        mode = parse(frame_mode, ConnectionFrameMode, "frame_mode")
        t_val = _require_nonnegative_float(diffusion_time, "diffusion_time")

        self.n_components = n_comp
        self.intrinsic_dim = m_val
        self.bandwidth = bw
        self.alpha = alpha_val
        self.n_neighbors = k_val
        self.frame_mode = mode
        self.enforce_so = enforce_so
        self.diffusion_time = t_val

    def _resolve_intrinsic_dim(self, feature_dim: int, /) -> int:
        match self.frame_mode:
            case "local_pca":
                if feature_dim < 2:
                    raise ValueError(
                        "frame_mode='local_pca' requires feature_count >= 2."
                    )
                m = (
                    min(2, feature_dim - 1)
                    if self.intrinsic_dim is None
                    else self.intrinsic_dim
                )
                if m >= feature_dim:
                    raise ValueError(
                        f"intrinsic_dim ({m}) must satisfy 1 <= intrinsic_dim < "
                        f"feature_count ({feature_dim}) when frame_mode='local_pca'."
                    )
                return m
            case "identity":
                return 1 if self.intrinsic_dim is None else self.intrinsic_dim
            case _:
                assert_never(self.frame_mode)

    def fit_batch(self, batch: MLBatch, /, *, key: Any = None) -> FitResult:
        del key
        n, d = batch.sample_count, batch.feature_count
        m = self._resolve_intrinsic_dim(d)
        if self.frame_mode == "local_pca" and self.n_neighbors < m:
            raise ValueError(
                f"ConnectionSpectralEmbedding with frame_mode='local_pca' requires "
                f"n_neighbors ({self.n_neighbors}) >= intrinsic_dim ({m})."
            )
        if self.n_neighbors >= n:
            raise ValueError(
                "ConnectionSpectralEmbedding requires n_neighbors < samples."
            )
        if self.n_components > n * m:
            raise ValueError(
                "ConnectionSpectralEmbedding requires n_components <= samples * intrinsic_dim."
            )

        x, active, column_mask, inputs_finite, active_feature_count = (
            _prepare_manifold_batch(batch, require_real=True)
        )
        min_samples = max(
            self.n_neighbors + 1,
            math.ceil(self.n_components / m),
            m + 1 if self.frame_mode == "local_pca" else 2,
        )
        solved = _solve_connection_cases(
            x,
            active,
            case_shape=batch.case_shape,
            n_components=self.n_components,
            intrinsic_dim=m,
            n_neighbors=self.n_neighbors,
            bandwidth=self.bandwidth,
            alpha=self.alpha,
            frame_mode=self.frame_mode,
            enforce_so=self.enforce_so,
            diffusion_time=self.diffusion_time,
            min_samples=min_samples,
        )

        embedding = solved.embedding.reshape(batch.case_shape + (n, self.n_components, m))
        invariant_embedding = solved.invariant_embedding.reshape(
            batch.case_shape + (n, self.n_components)
        )
        frames = (
            None
            if solved.frames is None
            else solved.frames.reshape(batch.case_shape + (n, d, m))
        )
        eigenvalues = solved.eigenvalues.reshape(batch.case_shape + (self.n_components,))
        residual = solved.residual.reshape(batch.case_shape)

        effective = jnp.sum(active, axis=-1)
        output_finite = (
            jnp.all(jnp.isfinite(embedding), axis=(-3, -2, -1))
            & jnp.all(jnp.isfinite(invariant_embedding), axis=(-2, -1))
            & jnp.all(jnp.isfinite(eigenvalues), axis=-1)
        )
        if frames is not None:
            output_finite = output_finite & jnp.all(
                jnp.isfinite(frames), axis=(-3, -2, -1)
            )
        finite = inputs_finite & output_finite
        features_enough = (
            active_feature_count > m
            if self.frame_mode == "local_pca"
            else active_feature_count >= 1
        )
        enough = (effective >= min_samples) & features_enough
        connected = (solved.components == 1) & solved.degree_positive
        valid = finite & enough & connected & solved.converged & solved.frames_valid
        status = _fit_status(finite, enough, connected)
        status = jnp.where(
            finite & enough & connected & ~solved.converged, ML_NONCONVERGED, status
        )
        status = jnp.where(
            finite & enough & connected & solved.converged & ~solved.frames_valid,
            ML_RANK_DEFICIENT,
            status,
        ).astype(jnp.int32)

        diagnostics = ManifoldDiagnostics(
            valid=valid,
            status=status,
            objective=jnp.sum(
                jnp.maximum(eigenvalues, jnp.asarray(0.0, dtype=eigenvalues.dtype)),
                axis=-1,
            ),
            iterations=solved.iterations,
            effective_samples=effective,
            residual=residual,
            eigenvalues=eigenvalues,
            connected_components=solved.components,
            minimum_degree=solved.min_degree,
            maximum_degree=solved.max_degree,
            converged=solved.converged,
            method="connection-spectral-embedding",
        )
        model = ConnectionSpectralEmbeddingModel(
            x,
            active,
            column_mask,
            embedding,
            invariant_embedding,
            frames,
            eigenvalues,
            intrinsic_dim=m,
            bandwidth=self.bandwidth,
            alpha=self.alpha,
            n_neighbors=self.n_neighbors,
            frame_mode=self.frame_mode,
            enforce_so=self.enforce_so,
            diffusion_time=self.diffusion_time,
            case_shape=batch.case_shape,
        )
        return FitResult(
            model,
            diagnostics,
            valid=valid,
            status=status,
            method="connection-spectral-embedding",
            derivative_contract=_connection_fit_contract(model),
        )


__all__ = [
    "ConnectionFrameMode",
    "ConnectionSpectralEmbeddingModel",
    "ConnectionSpectralEmbeddingRecipe",
    "DiffusionMapModel",
    "DiffusionMapRecipe",
]
