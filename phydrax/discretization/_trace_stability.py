#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Certified discrete trace-inverse constants of pointwise conormal fluxes.

Nitsche and penalty impositions are coercive only when their penalty dominates
the discrete trace-inverse inequality

    ||q(v)||^2_{L2(F)} <= C_F a_K(v, v)   for every v in V_h(K),

between an owner's pointwise conormal flux ``q`` on a facet ``F`` and the
energy ``a_K`` of its physical operator on the side cell ``K``. The sharp
constant is the largest eigenvalue of the local pencil ``(B_F, A_K)`` on the
complement of the energy kernel, where ``B_F`` is the facet flux Gram matrix
and ``A_K`` the cell energy matrix. The constants here are those eigenvalues,
solved by the native batched dense Hermitian eigensolver; no hand-written
inverse-inequality formula is used.

The energy of a scalar diffusion operator vanishes on constants (``K = 1``),
linear elasticity vanishes on rigid-body modes (``K = 3`` in 2D, ``K = 6`` in
3D), and strictly coercive reaction-diffusion or mass-regularized operators
have zero kernel (``K = 0``). For ``K >= 1``, let ``R_hat`` be an orthonormal
row basis for the ``K`` cell moment rows on valid local DOFs. Whenever the
energy kernel ``C`` has exact dimension ``K``, ``R_hat C`` is nonsingular, and
the flux annihilates ``C`` (``T C = 0``), the deflated metric
``A_K + (tr(A_K) / K) R_hat^T R_hat`` is strictly positive definite and the
largest generalized eigenvalue of ``(T^T T, A_defl)`` equals ``C_F`` exactly.
All premises are certified rather than assumed: the energy kernel is solved
first, and sliver rank deficiencies (``k_obs > K``), missing kernel modes
(``k_obs < K``), rank-deficient or blind moments, or zero-energy fluxes are
refused fail-closed.
"""

from __future__ import annotations

from numbers import Integral
from typing import final, NoReturn

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier, nonnegative_integer
from ..linalg import DenseLinearOperator, FailurePolicy, OperatorProperties
from ..linalg.eigen import (
    DenseEigh,
    Eigenproblem,
    eigensolve,
    EigenSolvePolicy,
    EigenTolerancePolicy,
    GeneralizedEigenproblem,
)
from ..linalg.svd import (
    DenseSVD,
    svd,
    SVDProblem,
    SVDSolvePolicy,
    SVDTolerancePolicy,
)


def _validate_evidence_arrays(
    facets: ArrayLike,
    side_cells: ArrayLike,
    constants: ArrayLike,
    relative_residuals: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    facets_ = np.asarray(facets)
    cells = np.asarray(side_cells)
    values = np.asarray(constants, dtype=np.float64)
    residuals = np.asarray(relative_residuals, dtype=np.float64)
    count = facets_.shape[0] if facets_.ndim == 1 else -1
    if (
        count < 1
        or not np.issubdtype(facets_.dtype, np.integer)
        or not np.issubdtype(cells.dtype, np.integer)
        or cells.shape != facets_.shape
        or values.shape != facets_.shape
        or residuals.shape != facets_.shape
    ):
        raise ValueError(
            "Trace-inverse evidence needs one side cell, constant, and residual "
            "per selected facet."
        )
    if not (np.all(np.isfinite(values)) and np.all(values >= 0.0)):
        raise ValueError("Trace-inverse constants must be finite and nonnegative.")
    return facets_, cells, values, residuals


def _validate_rank_deficient_facets(
    rank_deficient_facets: ArrayLike | None, /
) -> np.ndarray:
    if rank_deficient_facets is None:
        return np.empty((0,), dtype=np.int32)
    raw_deficient = np.asarray(rank_deficient_facets)
    if raw_deficient.ndim != 1 or (
        raw_deficient.size > 0 and not np.issubdtype(raw_deficient.dtype, np.integer)
    ):
        raise ValueError("rank_deficient_facets must be a one-dimensional integer array.")
    return raw_deficient.astype(np.int32, copy=False)


@final
class TraceInverseEvidence(StrictModule, NonTrainableState):
    """Certified discrete trace-inverse constants of one pointwise conormal flux.

    For every selected facet (in the flux action's facet order) with side cell
    ``K``, ``constants`` holds ``C_F = max_{v in V_h(K)} ||q(v)||^2_F / a_K(v, v)``
    for the owner's pointwise flux ``q`` and cell energy ``a_K``.
    ``cell_multiplicity`` counts the selected facets that share each facet's
    side cell (a cell whose energy bounds several facet fluxes is shared among
    them). ``relative_residuals`` are the eigen-residuals of the certified
    modes. The facet norms were integrated by the facet rule ``facet_rule_id``,
    exact to ``facet_exact_degree`` for the flux degree the owner published.
    ``certify_trace_inverse`` refuses sliver rank-deficient facets fail-closed
    (so its returned evidence carries an empty ``rank_deficient_facets``),
    while explicit diagnostic evidence constructors may populate
    ``rank_deficient_facets`` to record rejected facet indices.
    """

    owner_id: str = eqx.field(static=True)
    flux_action_id: str = eqx.field(static=True)
    facets: Array
    side_cells: Array
    constants: Array
    cell_multiplicity: Array
    relative_residuals: Array
    facet_rule_id: str = eqx.field(static=True)
    facet_exact_degree: int = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    kernel_dimension: int = eqx.field(static=True)
    rank_deficient_facets: Array

    def __init__(
        self,
        *,
        owner_id: str,
        flux_action_id: str,
        facets: ArrayLike,
        side_cells: ArrayLike,
        constants: ArrayLike,
        relative_residuals: ArrayLike,
        facet_rule_id: str,
        facet_exact_degree: int,
        kernel_dimension: int = 1,
        rank_deficient_facets: ArrayLike | None = None,
    ) -> None:
        facets_, cells, values, residuals = _validate_evidence_arrays(
            facets, side_cells, constants, relative_residuals
        )
        kernel_dim = nonnegative_integer(kernel_dimension, "kernel_dimension")
        deficient = _validate_rank_deficient_facets(rank_deficient_facets)
        _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
        self.owner_id = canonical_identifier(owner_id, "owner_id")
        self.flux_action_id = canonical_identifier(flux_action_id, "flux_action_id")
        self.facets = jnp.asarray(facets_.astype(np.int32))
        self.side_cells = jnp.asarray(cells.astype(np.int32))
        self.constants = jnp.asarray(values)
        self.cell_multiplicity = jnp.asarray(counts[inverse].astype(np.int32))
        self.relative_residuals = jnp.asarray(residuals)
        self.facet_rule_id = canonical_identifier(facet_rule_id, "facet_rule_id")
        self.facet_exact_degree = nonnegative_integer(
            facet_exact_degree, "facet_exact_degree"
        )
        self.kernel_dimension = kernel_dim
        self.rank_deficient_facets = jnp.asarray(deficient, dtype=jnp.int32)
        payload: dict[str, object] = {
            "kind": "trace-inverse-evidence",
            "owner": self.owner_id,
            "flux": self.flux_action_id,
            "facets": array_tree_fingerprint(facets_.astype(np.int32)),
            "constants": array_tree_fingerprint(values),
            "rule": self.facet_rule_id,
            "exact_degree": self.facet_exact_degree,
        }
        if kernel_dim != 1:
            payload["kernel_dimension"] = kernel_dim
        if deficient.size > 0:
            payload["rank_deficient_facets"] = array_tree_fingerprint(deficient)
        self.evidence_id = canonical_fingerprint(payload)


def _require_real_numeric(array: Array, name: str, /) -> None:
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or not jnp.issubdtype(
        array.dtype, jnp.number
    ):
        raise TypeError(f"{name} must be real-valued.")


def _normalize_moments(
    moments: ArrayLike | None, count: int, width: int, /
) -> tuple[Array | None, int]:
    if moments is None:
        return None, 0
    cell_moments = jnp.asarray(moments)
    _require_real_numeric(cell_moments, "moments")
    if cell_moments.ndim == 2:
        if cell_moments.shape != (count, width):
            raise ValueError(
                "Two-dimensional trace-inverse moments must have shape (facets, local)."
            )
        return cell_moments[:, None, :], 1
    if cell_moments.ndim == 3:
        if cell_moments.shape[0] != count or cell_moments.shape[2] != width:
            raise ValueError(
                "Three-dimensional trace-inverse moments must have shape "
                "(facets, kernel_dimension, local)."
            )
        kernel_dim = cell_moments.shape[1]
        if kernel_dim == 0:
            return None, 0
        return cell_moments, kernel_dim
    raise ValueError(
        "Trace-inverse moments must be None, (facets, local), or "
        "(facets, kernel_dimension, local)."
    )


def _format_offending(
    facets_host: np.ndarray,
    observed: np.ndarray,
    selector: np.ndarray,
    /,
    *,
    lower_bound_only: bool = False,
) -> str:
    relation = ">=" if lower_bound_only else "="
    pairs = [
        f"{facets_host[index]}(k_obs{relation}{observed[index]})"
        for index in np.flatnonzero(selector).tolist()
    ]
    return ", ".join(pairs)


def _raise_excess_kernel(
    facets_host: np.ndarray,
    observed: np.ndarray,
    kernel_dimension: int,
    /,
    *,
    lower_bound_only: bool = False,
) -> NoReturn:
    details = _format_offending(
        facets_host,
        observed,
        observed > kernel_dimension,
        lower_bound_only=lower_bound_only,
    )
    if kernel_dimension == 1:
        raise ValueError(
            "The cell energy kernel is larger than the constants "
            f"(sliver rank deficiency: k_obs > 1 on facets [{details}]); "
            "the deflated trace-inverse metric would be singular."
        )
    raise ValueError(
        f"The cell energy kernel is larger than the declared "
        f"{kernel_dimension}-dimensional kernel (sliver rank deficiency: "
        f"k_obs > {kernel_dimension} on facets [{details}]); the deflated "
        "trace-inverse metric would be singular."
    )


def _raise_deficient_kernel(
    facets_host: np.ndarray, observed: np.ndarray, kernel_dimension: int, /
) -> NoReturn:
    details = _format_offending(facets_host, observed, observed < kernel_dimension)
    if kernel_dimension == 1:
        raise ValueError(
            "The cell energy has no kernel; the constant-deflated trace-inverse "
            "pencil applies only to a diffusion energy that vanishes on constants "
            f"(observed k_obs < 1 on facets [{details}])."
        )
    raise ValueError(
        f"The cell energy lacks the declared {kernel_dimension}-dimensional kernel "
        f"(observed k_obs < {kernel_dimension} on facets [{details}])."
    )


def _eigen_tolerance_policy(dtype: jnp.dtype, /) -> EigenTolerancePolicy:
    eps = float(np.finfo(dtype).eps)
    if eps <= 1e-12:
        return EigenTolerancePolicy()
    tol = max(1e-6, 1024.0 * eps)
    return EigenTolerancePolicy(relative=tol, absolute=tol, orthogonality=tol)


def _batched_dense_svd(
    matrices: Array,
    count: int,
    flux_action_id: str,
    tag: str,
    /,
) -> tuple[Array, Array, Array]:
    """Solve a batch of small dense SVDs using native ``phydrax.linalg.svd``."""
    tol = max(1e-7, float(1024.0 * np.finfo(matrices.dtype).eps))
    policy = SVDSolvePolicy(
        DenseSVD(),
        count=count,
        which="largest",
        tolerance=SVDTolerancePolicy(residual=tol, orthogonality=tol),
        failure=FailurePolicy("status"),
    )
    problem_id = canonical_fingerprint({"kind": tag, "flux": flux_action_id})

    def solve_one(mat: Array) -> tuple[Array, Array, Array]:
        result = svd(
            SVDProblem(DenseLinearOperator(mat), problem_id=problem_id),
            policy=policy,
        )
        return result.singular_values, result.right_coordinates, result.successful

    singular_values, right_coordinates, successful = jax.vmap(solve_one)(matrices)
    return singular_values, jnp.swapaxes(right_coordinates, -2, -1), successful


def _orthonormalize_moments(
    moments: Array,
    mask: Array,
    roundoff: Array,
    flux_action_id: str,
    /,
) -> Array:
    """Orthonormalize ``(F, K, L)`` moment rows on valid local DOFs via native SVD."""
    singular_values, vh, successful = _batched_dense_svd(
        moments, moments.shape[1], flux_action_id, "trace-inverse-moment-svd"
    )
    if not bool(jnp.all(successful)):
        raise ValueError("The local moment SVD did not converge.")
    zero = jnp.asarray(0.0, dtype=moments.dtype)
    leading = singular_values[:, 0]
    trailing = singular_values[:, -1]
    if not bool(jnp.all(leading > zero) & jnp.all(trailing > roundoff * leading)):
        raise ValueError(
            "Every trace-inverse cell requires full-rank nonzero basis moments "
            "matching the declared kernel dimension."
        )
    return jnp.where(mask[:, None, :], vh, zero)


def _resolve_excess_kernel_counts(
    padded_energy: Array,
    bound: Array,
    k_obs: np.ndarray,
    kernel_dimension: int,
    modes: int,
    self_adjoint: OperatorProperties,
    flux_action_id: str,
    /,
) -> tuple[np.ndarray, bool]:
    """Compute exact excess kernel dimensions on offending facets when spectrum was truncated."""
    width = padded_energy.shape[-1]
    if modes >= width:
        return k_obs, False
    offending = np.flatnonzero(k_obs > kernel_dimension)
    offending_idx = jnp.asarray(offending, dtype=jnp.int32)
    full_kernel = eigensolve(
        Eigenproblem(
            DenseLinearOperator(padded_energy[offending_idx], properties=self_adjoint),
            problem_id=canonical_fingerprint(
                {"kind": "trace-inverse-energy-kernel-full", "flux": flux_action_id}
            ),
        ),
        policy=EigenSolvePolicy(
            DenseEigh(),
            count=width,
            which="smallest-algebraic",
            tolerance=_eigen_tolerance_policy(padded_energy.dtype),
        ),
    )
    if not bool(jnp.all(full_kernel.successful)):
        return k_obs, True
    exact_counts = np.asarray(
        jnp.sum(full_kernel.eigenvalues <= bound[offending_idx, None], axis=-1),
        dtype=np.int64,
    )
    resolved = k_obs.copy()
    resolved[offending] = exact_counts
    return resolved, False


def _certify_general_energy_kernel(
    rows: Array,
    padded_energy: Array,
    moments: Array | None,
    mask: Array,
    energy_scale: Array,
    self_adjoint: OperatorProperties,
    flux_action_id: str,
    facets_host: np.ndarray,
    kernel_dimension: int,
    /,
) -> Array | None:
    """Certify a ``K``-D energy kernel, sliver rank, moment visibility, and zero flux."""
    dtype = padded_energy.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    valid_counts = jnp.sum(mask, axis=-1)
    valid_host = np.asarray(valid_counts, dtype=np.int64)
    required = max(1, kernel_dimension)
    if np.any(valid_host < required):
        bad = facets_host[valid_host < required].tolist()
        raise ValueError(
            f"Kernel dimension K={kernel_dimension} exceeds valid local DOF count "
            f"on facets {bad}."
        )
    modes = min(kernel_dimension + 1, padded_energy.shape[-1])
    kernel = eigensolve(
        Eigenproblem(
            DenseLinearOperator(padded_energy, properties=self_adjoint),
            problem_id=canonical_fingerprint(
                {"kind": "trace-inverse-energy-kernel", "flux": flux_action_id}
            ),
        ),
        policy=EigenSolvePolicy(
            DenseEigh(),
            count=modes,
            which="smallest-algebraic",
            tolerance=_eigen_tolerance_policy(dtype),
        ),
    )
    if not bool(jnp.all(kernel.successful)):
        raise ValueError("The local energy-kernel eigensolve did not converge.")
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    roundoff = jnp.asarray(16.0, dtype=dtype) * valid_counts.astype(dtype) * eps
    bound = roundoff * energy_scale
    values = kernel.eigenvalues
    if bool(jnp.any(values[:, 0] < -bound)):
        raise ValueError(
            "The cell energy has a negative eigenvalue and is not positive semidefinite."
        )
    k_obs = np.asarray(jnp.sum(values <= bound[:, None], axis=-1), dtype=np.int64)
    if np.any(k_obs > kernel_dimension):
        resolved_obs, lower_bound_only = _resolve_excess_kernel_counts(
            padded_energy,
            bound,
            k_obs,
            kernel_dimension,
            modes,
            self_adjoint,
            flux_action_id,
        )
        _raise_excess_kernel(
            facets_host,
            resolved_obs,
            kernel_dimension,
            lower_bound_only=lower_bound_only,
        )
    if np.any(k_obs < kernel_dimension):
        _raise_deficient_kernel(facets_host, k_obs, kernel_dimension)
    if kernel_dimension == 0 or moments is None:
        return None
    r_hat = _orthonormalize_moments(moments, mask, roundoff, flux_action_id)
    basis = kernel.eigenvectors[:, :, :kernel_dimension]
    overlap = ein.contract("fkl,flm->fkm", r_hat, basis)
    overlap_sv, _, overlap_ok = _batched_dense_svd(
        overlap, kernel_dimension, flux_action_id, "trace-inverse-overlap-svd"
    )
    if not bool(jnp.all(overlap_ok)):
        raise ValueError("The local kernel-moment overlap SVD did not converge.")
    min_sv = overlap_sv[:, -1]
    if not bool(jnp.all(min_sv * min_sv > roundoff)):
        raise ValueError(
            "The cell moments do not see the energy kernel; the deflated "
            "trace-inverse metric would be singular."
        )
    gap = values[:, kernel_dimension] if modes > kernel_dimension else energy_scale
    flux_proj = ein.contract("fql,flk->fqk", rows, basis)
    flux = jnp.sqrt(jnp.sum(flux_proj * flux_proj, axis=(-2, -1)))
    flux_scale = jnp.sqrt(jnp.sum(rows * rows, axis=(-2, -1)))
    if not bool(jnp.all(flux <= roundoff * flux_scale * (one + energy_scale / gap))):
        raise ValueError(
            "The flux does not vanish on the cell energy kernel: a zero-energy "
            "state carries flux, so no finite trace-inverse constant exists."
        )
    return r_hat


def rigid_body_moment_rows(
    coordinates: ArrayLike, valid: ArrayLike, /, *, dimension: int
) -> Array:
    """Build exact 2D (K=3) or 3D (K=6) nodal rigid-body kernel moment rows.

    Returns an array of shape ``(facets, K, num_nodes * dimension)`` in
    node-major ``(node * dimension + component)`` order, centered and length-
    normalized per facet with padded slots zeroed.
    """
    if isinstance(dimension, bool) or not isinstance(dimension, Integral):
        raise TypeError("dimension must be an integer (2 or 3).")
    dim = int(dimension)
    if dim not in (2, 3):
        raise ValueError("dimension must be 2 or 3.")
    coords = jnp.asarray(coordinates)
    _require_real_numeric(coords, "coordinates")
    dtype = coords.dtype if jnp.issubdtype(coords.dtype, jnp.floating) else jnp.float64
    coords = coords.astype(dtype)
    if (
        coords.ndim != 3
        or coords.shape[0] < 1
        or coords.shape[1] < 1
        or coords.shape[2] != dim
    ):
        raise ValueError(
            f"coordinates must have shape (facets >= 1, num_nodes >= 1, {dim})."
        )
    count, num_nodes, _ = coords.shape
    width = num_nodes * dim
    valid_arr = jnp.asarray(valid, dtype=jnp.bool_)
    if valid_arr.shape == (count, num_nodes):
        node_mask = valid_arr
        dof_mask = jnp.repeat(valid_arr, dim, axis=-1)
    elif valid_arr.shape == (count, width):
        dof_mask = valid_arr
        node_mask = jnp.any(valid_arr.reshape((count, num_nodes, dim)), axis=-1)
    else:
        raise ValueError(
            f"valid must have shape ({count}, {num_nodes}) or ({count}, {width})."
        )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    active_count = jnp.sum(node_mask, axis=-1, keepdims=True)
    active_nodes = jnp.maximum(
        active_count, jnp.asarray(1, dtype=active_count.dtype)
    ).astype(dtype)
    masked_coords = jnp.where(node_mask[:, :, None], coords, zero)
    center = jnp.sum(masked_coords, axis=1, keepdims=True) / active_nodes[:, :, None]
    rel = jnp.where(node_mask[:, :, None], coords - center, zero)
    rms = jnp.sqrt(jnp.sum(rel * rel, axis=(1, 2)) / active_nodes[:, 0])
    scale = jnp.where(rms > zero, rms, one)
    scaled = rel / scale[:, None, None]
    ones = jnp.ones((count, num_nodes), dtype=dtype)
    zeros = jnp.zeros((count, num_nodes), dtype=dtype)
    if dim == 2:
        tx = jnp.stack((ones, zeros), axis=-1)
        ty = jnp.stack((zeros, ones), axis=-1)
        rz = jnp.stack((-scaled[:, :, 1], scaled[:, :, 0]), axis=-1)
        modes = jnp.stack((tx, ty, rz), axis=1)
    else:
        tx = jnp.stack((ones, zeros, zeros), axis=-1)
        ty = jnp.stack((zeros, ones, zeros), axis=-1)
        tz = jnp.stack((zeros, zeros, ones), axis=-1)
        rx = jnp.stack((zeros, -scaled[:, :, 2], scaled[:, :, 1]), axis=-1)
        ry = jnp.stack((scaled[:, :, 2], zeros, -scaled[:, :, 0]), axis=-1)
        rz = jnp.stack((-scaled[:, :, 1], scaled[:, :, 0], zeros), axis=-1)
        modes = jnp.stack((tx, ty, tz, rx, ry, rz), axis=1)
    rows = modes.reshape((count, modes.shape[1], width))
    return jnp.where(dof_mask[:, None, :], rows, zero)


def _deflated_metric(
    matrices: Array,
    energy_scale: Array,
    masked_moments: Array | None,
    r_hat: Array | None,
    mask: Array,
    pair: Array,
    identity: Array,
    kernel_dimension: int,
    /,
) -> Array:
    """Form the strictly positive definite deflated cell metric on valid/padded DOFs."""
    dtype = matrices.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    if kernel_dimension == 0 or r_hat is None or masked_moments is None:
        deflated = matrices
    elif kernel_dimension == 1:
        moments_1d = masked_moments[:, 0, :]
        scale = energy_scale / jnp.sum(moments_1d * moments_1d, axis=-1)
        deflated = matrices + scale[:, None, None] * ein.contract(
            "fl,fm->flm", moments_1d, moments_1d
        )
    else:
        weight = energy_scale / jnp.asarray(kernel_dimension, dtype=dtype)
        deflated = matrices + weight[:, None, None] * ein.contract(
            "fkl,fkm->flm", r_hat, r_hat
        )
    # Padded slots carry no flux; an identity metric there keeps them inert.
    return jnp.where(pair, deflated, jnp.where(mask[:, :, None], zero, identity))


def _prepare_trace_inverse_inputs(
    flux_rows: ArrayLike,
    energy: ArrayLike,
    moments: ArrayLike | None,
    valid: ArrayLike,
    facets: ArrayLike,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array | None,
    Array,
    Array,
    Array,
    np.ndarray,
    int,
]:
    """Validate shapes, unify floating dtype strictly, mask padded DOFs, and form Gram."""
    rows_raw = jnp.asarray(flux_rows)
    matrices_raw = jnp.asarray(energy)
    _require_real_numeric(rows_raw, "flux_rows")
    _require_real_numeric(matrices_raw, "energy")
    mask = jnp.asarray(valid, dtype=jnp.bool_)
    count, _, width = rows_raw.shape if rows_raw.ndim == 3 else (0, 0, 0)
    if (
        count < 1
        or matrices_raw.shape != (count, width, width)
        or mask.shape != (count, width)
    ):
        raise ValueError(
            "Trace-inverse data must be (facets, sites, local) flux rows with "
            "(facets, local, local) energies and (facets, local) masks."
        )
    facets_host = np.asarray(facets)
    if facets_host.shape != (count,) or not np.issubdtype(facets_host.dtype, np.integer):
        raise ValueError(
            "Trace-inverse facets must be an integer array matching the facet count."
        )
    moments_raw, kernel_dimension = _normalize_moments(moments, count, width)
    raw_dtypes = (
        (rows_raw.dtype, matrices_raw.dtype)
        if moments_raw is None
        else (rows_raw.dtype, matrices_raw.dtype, moments_raw.dtype)
    )
    promoted = jnp.dtype(np.result_type(*raw_dtypes))
    dtype = promoted if jnp.issubdtype(promoted, jnp.floating) else jnp.float64
    rows = rows_raw.astype(dtype)
    matrices = matrices_raw.astype(dtype)
    cell_moments = None if moments_raw is None else moments_raw.astype(dtype)
    moments_finite = (
        jnp.asarray(True, dtype=jnp.bool_)
        if cell_moments is None
        else jnp.all(jnp.isfinite(cell_moments))
    )
    if not bool(
        jnp.all(jnp.isfinite(rows)) & jnp.all(jnp.isfinite(matrices)) & moments_finite
    ):
        raise ValueError("Trace-inverse data must be finite.")
    zero = jnp.asarray(0.0, dtype=dtype)
    pair = mask[:, :, None] & mask[:, None, :]
    matrices = jnp.where(pair, matrices, zero)
    gram = jnp.where(pair, ein.contract("fql,fqm->flm", rows, rows), zero)
    rows = jnp.where(mask[:, None, :], rows, zero)
    masked_moments = (
        None if cell_moments is None else jnp.where(mask[:, None, :], cell_moments, zero)
    )
    energy_scale = jnp.trace(matrices, axis1=-2, axis2=-1)
    if not bool(jnp.all(energy_scale > zero)):
        raise ValueError(
            "Every trace-inverse cell needs a nonzero energy; a vanishing energy "
            "bounds no flux."
        )
    return (
        rows,
        matrices,
        gram,
        masked_moments,
        mask,
        pair,
        energy_scale,
        facets_host,
        kernel_dimension,
    )


def certify_trace_inverse(
    flux_rows: ArrayLike,
    energy: ArrayLike,
    moments: ArrayLike | None,
    valid: ArrayLike,
    /,
    *,
    owner_id: str,
    flux_action_id: str,
    facets: ArrayLike,
    side_cells: ArrayLike,
    facet_rule_id: str,
    facet_exact_degree: int,
) -> TraceInverseEvidence:
    """Solve the local trace-inverse pencils of one flux and certify their constants.

    ``flux_rows[f, q, l] = sqrt(w_q) q(phi_l)(x_q)`` samples the flux of every
    local basis function of facet ``f``'s side cell on an exact facet rule, so
    ``B_F = T^T T``. ``energy[f]`` is the side cell's energy matrix ``A_K`` and
    ``valid[f, l]`` marks the real local slots of padded cells. ``moments``
    declares the cell energy kernel: ``None`` (or shape ``(F, 0, L)``) certifies
    a strictly positive definite energy (``K = 0``), ``(F, L)`` certifies a 1-D
    constant kernel (``K = 1``), and ``(F, K, L)`` certifies a general ``K``-D
    kernel (such as 2D or 3D elasticity rigid-body modes). Refuses nonfinite
    data, sliver rank deficiencies (``k_obs > K``), missing kernel modes
    (``k_obs < K``), rank-deficient or blind moments, a flux that does not
    annihilate the energy kernel, or a failed eigensolve.
    """
    (
        rows,
        matrices,
        gram,
        masked_moments,
        mask,
        pair,
        energy_scale,
        facets_host,
        kernel_dimension,
    ) = _prepare_trace_inverse_inputs(flux_rows, energy, moments, valid, facets)
    width = rows.shape[-1]
    self_adjoint = OperatorProperties(
        self_adjoint=True, evidence={"self_adjoint": "construction"}
    )
    identity = jnp.eye(width, dtype=matrices.dtype)[None, :, :]
    padded_energy = jnp.where(
        mask[:, :, None], matrices, energy_scale[:, None, None] * identity
    )
    r_hat = _certify_general_energy_kernel(
        rows,
        padded_energy,
        masked_moments,
        mask,
        energy_scale,
        self_adjoint,
        flux_action_id,
        facets_host.astype(np.int32, copy=False),
        kernel_dimension,
    )
    metric = _deflated_metric(
        matrices,
        energy_scale,
        masked_moments,
        r_hat,
        mask,
        pair,
        identity,
        kernel_dimension,
    )
    positive = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )
    solved = eigensolve(
        GeneralizedEigenproblem(
            DenseLinearOperator(gram, properties=self_adjoint),
            DenseLinearOperator(metric, properties=positive),
            problem_id=canonical_fingerprint(
                {"kind": "trace-inverse-pencils", "flux": flux_action_id}
            ),
        ),
        policy=EigenSolvePolicy(
            DenseEigh(),
            count=1,
            which="largest-algebraic",
            tolerance=_eigen_tolerance_policy(matrices.dtype),
        ),
    )
    if not bool(jnp.all(solved.successful)):
        raise ValueError(
            "The local trace-inverse eigensolve did not certify every facet; the "
            "flux and energy pencils are not a supported pair."
        )
    return TraceInverseEvidence(
        owner_id=owner_id,
        flux_action_id=flux_action_id,
        facets=facets_host,
        side_cells=side_cells,
        constants=np.asarray(solved.eigenvalues[:, 0]),
        relative_residuals=np.asarray(solved.diagnostics.relative_residuals[:, 0]),
        facet_rule_id=facet_rule_id,
        facet_exact_degree=facet_exact_degree,
        kernel_dimension=kernel_dimension,
    )


__all__ = [
    "certify_trace_inverse",
    "rigid_body_moment_rows",
    "TraceInverseEvidence",
]
