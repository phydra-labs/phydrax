#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._compute import _ml as _native_ml
from ..._differentiation import (
    DerivativeRoute,
    DerivativeSurface,
    GradientLevel,
    SurfaceDerivative,
)
from ...linalg import (
    ArraySpace,
    DenseLinearOperator,
    FunctionLinearOperator,
    MaterializationPolicy,
    OperatorProperties,
)
from ...linalg.eigen import (
    DenseEigh,
    Eigenproblem,
    eigensolve,
    EigenSolvePolicy,
    EigenTolerancePolicy,
    RestartedLanczos,
)
from ...typing import parse
from .._batch import MLBatch, WeightPolicy
from .._contracts import (
    AbstractRecipe,
    FitResult,
    ML_INSUFFICIENT_DATA,
    ML_NONCONVERGED,
    ML_NONFINITE,
    ML_SUCCESS,
    prediction_fit_contract,
)
from ._common import (
    active_data,
    cluster_sums,
    ClusterDiagnostics,
    distances_to_centers,
    effective_sample_count,
    HardClusterModel,
    nonnegative_scalar,
    pairwise_distances,
    positive_scalar,
    SoftClusterModel,
)
from ._kmeans import embedding_labels


AgglomerativeLinkage: TypeAlias = Literal["ward", "centroid"]


def _rbf_action(x: Array, w: Array, gamma: Array, vector: Array) -> Array:
    """Exact adjacency action with fixed-size pair tiles, excluding self edges."""
    n = x.shape[0]
    b = 64
    padded = ((n + b - 1) // b) * b
    points = jnp.pad(x, ((0, padded - n), (0, 0)))
    weights = jnp.pad(w, ((0, padded - n),))
    v = jnp.pad(vector, ((0, padded - n),))
    output = jnp.zeros((padded,), dtype=w.dtype)

    def row_step(i: Array, output: Array) -> Array:
        query = jax.lax.dynamic_slice_in_dim(points, i * b, b)
        qw = jax.lax.dynamic_slice_in_dim(weights, i * b, b)

        def column_step(j: Array, total: Array) -> Array:
            support = jax.lax.dynamic_slice_in_dim(points, j * b, b)
            sw = jax.lax.dynamic_slice_in_dim(weights, j * b, b)
            sv = jax.lax.dynamic_slice_in_dim(v, j * b, b)
            difference = query[:, None, :] - support[None, :, :]
            squared = jnp.real(jnp.sum(jnp.conj(difference) * difference, axis=-1))
            adjacency = jnp.exp(-gamma * jnp.maximum(squared, 0.0)) * jnp.sqrt(
                qw[:, None] * sw[None, :]
            )
            distinct = (i * b + jnp.arange(b))[:, None] != (j * b + jnp.arange(b))[
                None, :
            ]
            return total + jnp.where(distinct, adjacency, 0.0) @ sv

        value = jax.lax.fori_loop(
            0, padded // b, column_step, jnp.zeros((b,), dtype=w.dtype)
        )
        return jax.lax.dynamic_update_slice_in_dim(output, value, i * b, axis=0)

    return jax.lax.fori_loop(0, padded // b, row_step, output)[:n]


def _partial_spectrum(
    x: Array,
    w: Array,
    gamma: Array,
    count: int,
    method: RestartedLanczos,
    component_tolerance: Array | float = 1e-7,
) -> tuple[Array, Array, Array, Array, Array]:
    n = x.shape[0]
    degree = _rbf_action(x, w, gamma, jnp.ones_like(w))
    inverse_root = jnp.where(degree > 0.0, jax.lax.rsqrt(degree), 0.0)

    def action(vector: Array) -> Array:
        normalized = inverse_root * _rbf_action(x, w, gamma, inverse_root * vector)
        return jnp.where(w > 0.0, vector - normalized, 2.0 * vector)

    space = ArraySpace((n,), dtype=w.dtype)
    operator = FunctionLinearOperator(
        action,
        source=space,
        target=space,
        transpose_action=action,
        properties=OperatorProperties(
            self_adjoint=True, evidence={"self_adjoint": "construction"}
        ),
        operator_id="spectral-clustering-normalized-laplacian",
    )
    solved = eigensolve(
        Eigenproblem(operator),
        policy=EigenSolvePolicy(
            method,
            count=min(count, n - 1),
            tolerance=EigenTolerancePolicy(relative=1e-10, absolute=1e-11),
            key=jax.random.key(0),
        ),
    )
    vectors = solved.eigenvectors
    if not isinstance(vectors, Array):
        raise TypeError("Spectral clustering requires an array eigenspace.")
    residual = solved.diagnostics.residual_norms
    values = solved.eigenvalues
    if count == n:
        # The one omitted eigenvalue is exactly the trace minus the retained sum.
        # No omitted eigenvector is needed for the clustering embedding.
        omitted = jnp.sum(jnp.where(w > 0.0, 1.0, 2.0)) - jnp.sum(values)
        values = jnp.concatenate((values, omitted[None]))
        residual = jnp.concatenate((residual, jnp.sum(residual)[None]))
        vectors = jnp.pad(vectors, ((0, 0), (0, 1)))
    gaps = jnp.diff(values)
    certified = jnp.all(solved.converged & solved.mode_mask) & jnp.all(
        gaps > residual[:-1] + residual[1:] + 1e-10
    )
    threshold_certified = jnp.all(
        (values + residual < component_tolerance)
        | (values - residual >= component_tolerance)
    ) & (values[-1] - residual[-1] >= component_tolerance)
    certified = certified & threshold_certified
    return values, vectors, degree, certified, residual


class SpectralClustering(AbstractRecipe):
    cluster_count: int = eqx.field(static=True)
    gamma: Array
    temperature: Array
    kmeans_iterations: int = eqx.field(static=True)
    eigenvalue_tolerance: Array
    weight_policy: WeightPolicy = eqx.field(static=True)
    eigen_method: DenseEigh | RestartedLanczos
    dense_workspace_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        cluster_count: int,
        /,
        *,
        gamma: float = 1.0,
        temperature: float = 1.0,
        kmeans_iterations: int = 32,
        eigenvalue_tolerance: float = 1e-7,
        weight_policy: WeightPolicy = "statistical",
        eigen_method: DenseEigh | RestartedLanczos | None = None,
        dense_workspace_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        method = RestartedLanczos() if eigen_method is None else eigen_method
        if not isinstance(method, (DenseEigh, RestartedLanczos)):
            raise TypeError("eigen_method must be DenseEigh or RestartedLanczos.")
        if dense_workspace_bytes <= 0:
            raise ValueError("dense_workspace_bytes must be positive.")
        if cluster_count <= 0 or kmeans_iterations <= 0:
            raise ValueError("cluster_count and kmeans_iterations must be positive.")
        self.cluster_count = int(cluster_count)
        self.gamma = positive_scalar(gamma, "gamma")
        self.temperature = positive_scalar(temperature, "temperature")
        self.kmeans_iterations = int(kmeans_iterations)
        self.eigenvalue_tolerance = nonnegative_scalar(
            eigenvalue_tolerance, "eigenvalue_tolerance"
        )
        self.weight_policy = weight_policy
        self.eigen_method = method
        self.dense_workspace_bytes = dense_workspace_bytes

    def fit_batch(self, batch: MLBatch, /, *, key: Any = None) -> FitResult:
        del key
        if self.cluster_count > batch.sample_count:
            raise ValueError("cluster_count cannot exceed sample capacity.")
        x, w, active, invalid = active_data(batch, self.weight_policy)
        n = batch.sample_count
        case_count = w.size // n
        if isinstance(self.eigen_method, DenseEigh):
            workspace_entries = (6 + x.shape[-1]) * case_count * n * n
            MaterializationPolicy(
                max_entries=workspace_entries, max_bytes=self.dense_workspace_bytes
            ).require(workspace_entries, jnp.result_type(x, w))
            distance = pairwise_distances(x, "squared-euclidean")
            adjacency = jnp.exp(-self.gamma * distance) * jnp.sqrt(
                w[..., :, None] * w[..., None, :]
            )
            pair_active = active[..., :, None] & active[..., None, :]
            adjacency = jnp.where(
                pair_active & ~jnp.eye(n, dtype=jnp.bool_), adjacency, 0.0
            )
            degree = jnp.sum(adjacency, axis=-1)
            inverse_root = jnp.where(degree > 0.0, jax.lax.rsqrt(degree), 0.0)
            normalized = (
                inverse_root[..., :, None] * adjacency * inverse_root[..., None, :]
            )
            laplacian = jnp.eye(n, dtype=adjacency.dtype) - normalized
            laplacian = jnp.where(pair_active, laplacian, 0.0)
            laplacian = laplacian.at[..., jnp.arange(n), jnp.arange(n)].set(
                jnp.where(active, jnp.diagonal(laplacian, axis1=-2, axis2=-1), 2.0)
            )
            operator = DenseLinearOperator(
                laplacian,
                operator_id="spectral-clustering-dense-laplacian",
                properties=OperatorProperties(
                    self_adjoint=True, evidence={"self_adjoint": "construction"}
                ),
            )
            solved = eigensolve(
                Eigenproblem(operator),
                policy=EigenSolvePolicy(
                    self.eigen_method,
                    count=n,
                    materialization=MaterializationPolicy(
                        max_entries=n * n, max_bytes=self.dense_workspace_bytes
                    ),
                ),
            )
            eigenvalues = solved.eigenvalues
            eigenvectors = solved.eigenvectors
            if not isinstance(eigenvectors, Array):
                raise TypeError("Spectral clustering requires an array eigenspace.")
            eigen_residuals = solved.diagnostics.residual_norms
            certified = jnp.all(solved.converged & solved.mode_mask, axis=-1)
        else:
            if self.cluster_count >= n:
                raise ValueError(
                    "Partial spectral clustering requires an additional isolation mode; select budgeted DenseEigh."
                )
            cases = x.reshape((-1, n, x.shape[-1]))
            weights = w.reshape((-1, n))
            method = self.eigen_method
            values, vectors, degrees, certification, residuals = jax.vmap(
                lambda a, b: _partial_spectrum(
                    a,
                    b,
                    self.gamma,
                    self.cluster_count + 1,
                    method,
                    self.eigenvalue_tolerance,
                )
            )(cases, weights)
            eigenvalues = values.reshape(batch.case_shape + (self.cluster_count + 1,))
            eigen_residuals = residuals.reshape(
                batch.case_shape + (self.cluster_count + 1,)
            )
            eigenvectors = vectors.reshape(batch.case_shape + (n, self.cluster_count + 1))
            degree = degrees.reshape(batch.case_shape + (n,))
            certified = certification.reshape(batch.case_shape) & (
                eigenvalues[..., -1] > self.eigenvalue_tolerance
            )
        embedding = eigenvectors[..., :, : self.cluster_count]
        pivot = jnp.argmax(jnp.abs(embedding), axis=-2)
        phase_value = jnp.take_along_axis(
            embedding, pivot[..., None, :], axis=-2
        ).squeeze(-2)
        phase = jnp.where(
            jnp.abs(phase_value) > 0.0, phase_value / jnp.abs(phase_value), 1.0
        )
        embedding = embedding * jnp.conj(phase)[..., None, :]
        embedding = embedding / jnp.maximum(
            jnp.linalg.norm(embedding, axis=-1, keepdims=True), jnp.finfo(w.dtype).tiny
        )
        labels, cluster_mass = embedding_labels(
            embedding, w, self.cluster_count, self.kmeans_iterations
        )
        (sums,) = cluster_sums(
            (w[..., :, None] * x,),
            labels,
            w > 0.0,
            self.cluster_count,
            accumulation="fast",
        )
        centers = sums / jnp.maximum(cluster_mass, jnp.finfo(w.dtype).tiny)[..., :, None]
        active_clusters = cluster_mass > 0.0
        sample_distance = distances_to_centers(
            x, centers, "squared-euclidean", batch.case_shape
        )
        objective = jnp.sum(w * jnp.min(sample_distance, axis=-1), axis=-1) / jnp.maximum(
            jnp.sum(w, axis=-1), jnp.finfo(w.dtype).tiny
        )
        component_count = jnp.sum(
            eigenvalues < self.eigenvalue_tolerance, axis=-1
        ) + jnp.sum(active & (degree <= 0.0), axis=-1)
        disconnected = component_count > 1
        component_overflow = component_count > self.cluster_count
        enough = jnp.sum(active, axis=-1) >= self.cluster_count
        finite = jnp.isfinite(objective) & jnp.all(jnp.isfinite(embedding), axis=(-2, -1))
        valid = (
            enough
            & finite
            & ~invalid
            & ~component_overflow
            & certified
            & jnp.all(active_clusters, axis=-1)
        )
        status = jnp.where(
            invalid | ~finite,
            ML_NONFINITE,
            jnp.where(
                ~enough | component_overflow | ~jnp.all(active_clusters, axis=-1),
                ML_INSUFFICIENT_DATA,
                jnp.where(certified, ML_SUCCESS, ML_NONCONVERGED),
            ),
        )
        model = SoftClusterModel(
            centers, active_clusters, self.temperature, method="spectral-clustering"
        )
        diagnostics = ClusterDiagnostics(
            valid=valid,
            status=status,
            objective=objective,
            iterations=self.kmeans_iterations,
            effective_samples=effective_sample_count(w),
            cluster_mass=cluster_mass,
            active_clusters=active_clusters,
            empty_clusters_seen=~jnp.all(active_clusters, axis=-1),
            converged=certified,
            degeneracy=disconnected | ~certified,
            method="spectral-clustering",
            eigenvalues=eigenvalues,
            eigen_residuals=eigen_residuals,
            eigen_method="dense-eigh"
            if isinstance(self.eigen_method, DenseEigh)
            else "restarted-lanczos",
        )
        contract = prediction_fit_contract(
            model._prediction_contract(),
            (
                SurfaceDerivative(
                    DerivativeSurface.FIT_FEATURES, GradientLevel.CONDITIONAL
                ),
                SurfaceDerivative(
                    DerivativeSurface.FIT_WEIGHTS, GradientLevel.CONDITIONAL
                ),
                SurfaceDerivative(
                    DerivativeSurface.FIT_HYPERPARAMETERS, GradientLevel.CONDITIONAL
                ),
            ),
            route=DerivativeRoute.SPECTRAL,
            nondifferentiable_outputs=("eigenvector ordering",),
            conditions=(
                "separated retained eigenspace",
                "fixed graph support",
                "fixed k-means assignments",
            ),
        )
        return FitResult(
            model,
            diagnostics,
            valid=valid,
            status=status,
            method="spectral-clustering",
            derivative_contract=contract,
        )


def _agglomerate_one(
    x: Array, w: Array, cluster_count: int, linkage: AgglomerativeLinkage
) -> tuple[Array, Array, Array, Array]:
    n = x.shape[-2]
    centers = x
    mass = w
    active = w > 0.0
    roots = jnp.arange(n, dtype=jnp.int32)
    tiny = jnp.finfo(w.dtype).tiny
    sample_count = jnp.asarray(n, dtype=roots.dtype)
    upper = jnp.triu(jnp.ones((n, n), dtype=jnp.bool_), 1)

    if linkage == "centroid":

        def centroid_step(
            _: Array, state: tuple[Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array]:
            cur_centers, cur_mass, cur_active, cur_roots = state
            difference = cur_centers[:, None, :] - cur_centers[None, :, :]
            distance = jnp.real(jnp.sum(jnp.conj(difference) * difference, axis=-1))
            candidates = cur_active[:, None] & cur_active[None, :] & upper
            should_merge = jnp.sum(cur_active) > cluster_count
            # Row-major flattening makes the first equal-distance pair lexicographic by (left, right).
            flat = jnp.argmin(
                jnp.where(
                    candidates, distance, jnp.asarray(jnp.inf, dtype=distance.dtype)
                ).reshape((-1,))
            ).astype(cur_roots.dtype)
            left = flat // sample_count
            right = flat % sample_count
            total = cur_mass[left] + cur_mass[right]
            merged = (
                cur_mass[left] * cur_centers[left] + cur_mass[right] * cur_centers[right]
            ) / jnp.maximum(total, tiny)
            cur_centers = jax.lax.cond(
                should_merge,
                lambda c: c.at[left].set(merged),
                lambda c: c,
                cur_centers,
            )
            cur_mass = jax.lax.cond(
                should_merge,
                lambda m: m.at[left].set(total).at[right].set(0.0),
                lambda m: m,
                cur_mass,
            )
            cur_active = jax.lax.cond(
                should_merge,
                lambda a: a.at[right].set(False),
                lambda a: a,
                cur_active,
            )
            cur_roots = jax.lax.cond(
                should_merge,
                lambda r: jnp.where(r == right, left, r),
                lambda r: r,
                cur_roots,
            )
            return cur_centers, cur_mass, cur_active, cur_roots

        centers, mass, active, roots = jax.lax.fori_loop(
            0, n, centroid_step, (centers, mass, active, roots)
        )
    else:
        difference = x[:, None, :] - x[None, :, :]
        sq_dist = jnp.maximum(
            jnp.real(jnp.sum(jnp.conj(difference) * difference, axis=-1)),
            jnp.asarray(0.0, dtype=w.dtype),
        )
        if linkage == "ward":
            dist_mat = (
                sq_dist
                * (mass[:, None] * mass[None, :])
                / jnp.maximum(mass[:, None] + mass[None, :], tiny)
            )
        else:
            dist_mat = jnp.sqrt(sq_dist)
        dist_zero = jnp.asarray(0.0, dtype=dist_mat.dtype)
        dist_inf = jnp.asarray(jnp.inf, dtype=dist_mat.dtype)

        def lw_step(
            _: Array, state: tuple[Array, Array, Array, Array, Array]
        ) -> tuple[Array, Array, Array, Array, Array]:
            cur_centers, cur_mass, cur_active, cur_roots, cur_dist = state
            candidates = cur_active[:, None] & cur_active[None, :] & upper
            should_merge = jnp.sum(cur_active) > cluster_count
            # Row-major flattening makes the first equal-distance pair lexicographic by (left, right).
            flat = jnp.argmin(
                jnp.where(candidates, cur_dist, dist_inf).reshape((-1,))
            ).astype(cur_roots.dtype)
            left = flat // sample_count
            right = flat % sample_count
            ma = cur_mass[left]
            mb = cur_mass[right]
            total = ma + mb
            merged = (ma * cur_centers[left] + mb * cur_centers[right]) / jnp.maximum(
                total, tiny
            )
            dak = cur_dist[left]
            dbk = cur_dist[right]
            dab = cur_dist[left, right]
            if linkage == "ward":
                nd = jnp.maximum(
                    ((ma + cur_mass) * dak + (mb + cur_mass) * dbk - cur_mass * dab)
                    / jnp.maximum(total + cur_mass, tiny),
                    dist_zero,
                )
            elif linkage == "average":
                nd = (ma * dak + mb * dbk) / jnp.maximum(total, tiny)
            elif linkage == "complete":
                nd = jnp.maximum(dak, dbk)
            else:
                nd = jnp.minimum(dak, dbk)
            nd = nd.astype(cur_dist.dtype).at[left].set(dist_zero)
            updated_dist = cur_dist.at[left, :].set(nd).at[:, left].set(nd)
            cur_centers = jax.lax.cond(
                should_merge,
                lambda c: c.at[left].set(merged),
                lambda c: c,
                cur_centers,
            )
            cur_mass = jax.lax.cond(
                should_merge,
                lambda m: m.at[left].set(total).at[right].set(0.0),
                lambda m: m,
                cur_mass,
            )
            cur_active = jax.lax.cond(
                should_merge,
                lambda a: a.at[right].set(False),
                lambda a: a,
                cur_active,
            )
            cur_roots = jax.lax.cond(
                should_merge,
                lambda r: jnp.where(r == right, left, r),
                lambda r: r,
                cur_roots,
            )
            cur_dist = jax.lax.cond(
                should_merge,
                lambda _: updated_dist,
                lambda d: d,
                cur_dist,
            )
            return cur_centers, cur_mass, cur_active, cur_roots, cur_dist

        centers, mass, active, roots, _ = jax.lax.fori_loop(
            0, n, lw_step, (centers, mass, active, roots, dist_mat)
        )

    indices = jnp.arange(n, dtype=roots.dtype)
    active_indices = jnp.argsort(jnp.where(active, indices, sample_count), stable=True)[
        :cluster_count
    ].astype(roots.dtype)
    final_centers = centers[active_indices]
    final_mass = mass[active_indices]
    labels = jnp.argmax(roots[:, None] == active_indices[None, :], axis=-1).astype(
        jnp.int32
    )
    labels = jnp.where(w > 0.0, labels, jnp.asarray(-1, dtype=jnp.int32))
    return final_centers, final_mass, labels, jnp.sum(active)


class AgglomerativeClustering(AbstractRecipe):
    cluster_count: int = eqx.field(static=True)
    linkage: AgglomerativeLinkage = eqx.field(static=True)
    weight_policy: WeightPolicy = eqx.field(static=True)

    def __init__(
        self,
        cluster_count: int,
        /,
        *,
        linkage: AgglomerativeLinkage = "ward",
        weight_policy: WeightPolicy = "statistical",
    ) -> None:
        if cluster_count <= 0:
            raise ValueError("invalid agglomerative clustering configuration.")
        linkage = parse(linkage, AgglomerativeLinkage, "linkage")
        self.cluster_count = int(cluster_count)
        self.linkage = linkage
        self.weight_policy = weight_policy

    def fit_batch(self, batch: MLBatch, /, *, key: Any = None) -> FitResult:
        del key
        if self.cluster_count > batch.sample_count:
            raise ValueError("cluster_count cannot exceed sample capacity.")
        x, w, active_samples, invalid = active_data(batch, self.weight_policy)
        n, p = x.shape[-2:]
        case_count = 1
        for size in batch.case_shape:
            case_count *= size
        x_cases = x.reshape((case_count, n, p))
        w_cases = w.reshape((case_count, n))
        if (
            case_count > 0
            and n > 0
            and p > 0
            and not jnp.iscomplexobj(x_cases)
            and not jnp.iscomplexobj(w_cases)
            and _native_ml.ml_compute_available()
            and _native_ml.is_concrete_cpu(x_cases, w_cases)
        ):
            native_out = _native_ml.agglomerative(
                np.asarray(x_cases),
                np.asarray(w_cases, dtype=np.float64),
                cluster_count=self.cluster_count,
                linkage=self.linkage,
                weight_is_f32=w.dtype == jnp.float32,
            )
            center_dtype = jnp.result_type(x, w)
            centers = jnp.asarray(native_out.centers, dtype=center_dtype)
            mass = jnp.asarray(native_out.mass, dtype=w.dtype)
            labels = jnp.asarray(native_out.labels, dtype=jnp.int32)
            final_count = jnp.asarray(native_out.final_count, dtype=jnp.int32)
        else:
            centers, mass, labels, final_count = jax.vmap(
                lambda values, weights: _agglomerate_one(
                    values, weights, self.cluster_count, self.linkage
                )
            )(x_cases, w_cases)
        centers = centers.reshape(batch.case_shape + (self.cluster_count, p))
        mass = mass.reshape(batch.case_shape + (self.cluster_count,))
        labels = labels.reshape(batch.case_shape + (n,))
        final_count = final_count.reshape(batch.case_shape)
        active_clusters = mass > 0.0
        distance = distances_to_centers(x, centers, "squared-euclidean", batch.case_shape)
        assigned_distance = jnp.take_along_axis(
            distance, jnp.maximum(labels, 0)[..., None], axis=-1
        ).squeeze(-1)
        objective = jnp.sum(w * assigned_distance, axis=-1) / jnp.maximum(
            jnp.sum(w, axis=-1), jnp.finfo(w.dtype).tiny
        )
        enough = jnp.sum(active_samples, axis=-1) >= self.cluster_count
        finite = jnp.isfinite(objective) & jnp.all(jnp.isfinite(centers), axis=(-2, -1))
        valid = enough & finite & ~invalid & (final_count == self.cluster_count)
        status = jnp.where(
            invalid | ~finite,
            ML_NONFINITE,
            jnp.where(
                ~enough | (final_count != self.cluster_count),
                ML_INSUFFICIENT_DATA,
                ML_SUCCESS,
            ),
        )
        model = HardClusterModel(
            centers, active_clusters, method="agglomerative-clustering"
        )
        diagnostics = ClusterDiagnostics(
            valid=valid,
            status=status,
            objective=objective,
            iterations=batch.sample_count,
            effective_samples=effective_sample_count(w),
            cluster_mass=mass,
            active_clusters=active_clusters,
            empty_clusters_seen=~jnp.all(active_clusters, axis=-1),
            converged=final_count == self.cluster_count,
            method="agglomerative-clustering",
        )
        contract = prediction_fit_contract(
            model._prediction_contract(),
            route=DerivativeRoute.STOPPED,
            nondifferentiable_outputs=("merge tree",),
            conditions=("deterministic lexicographic merge ties",),
        )
        return FitResult(
            model,
            diagnostics,
            valid=valid,
            status=status,
            method="agglomerative-clustering",
            derivative_contract=contract,
        )


__all__ = ["AgglomerativeClustering", "AgglomerativeLinkage", "SpectralClustering"]
