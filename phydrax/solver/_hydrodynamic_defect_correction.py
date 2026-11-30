#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Multi-fidelity BEM/MRS <-> LBM/MAC-IBM hydrodynamic defect correction."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    combine_admissibility,
    domain_guard,
    reason_bits_where,
    safe_norm,
)
from .._dtype_names import inexact_result_type
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import canonical_identifier, integer
from ..discretization._tensor_support import PreparedTensorGrid
from ..discretization.lattice_boltzmann._dynamics import (
    LatticeBoltzmannRuntimeParameters,
    PreparedLatticeBoltzmannDynamics,
)
from ..discretization.lattice_boltzmann._immersed import ImmersedBoundaryForcingPlan
from ..geometry import CompiledGeometry
from ..linalg import (
    DenseLinearOperator,
    DenseLU,
    DenseSVD,
    DifferentiationPolicy,
    FailurePolicy,
    LeastSquaresProblem,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    prepare,
    PreparedLinearSolve,
    solve,
)
from ..operators.integral.layer_potential._confined_stokes3d import (
    AbstractStokesWallKernel3D,
)
from ..operators.integral.layer_potential._regularized_stokes3d import (
    _regularized_stokeslet_blocks,
    force_sums,
    rigid_velocity_modes,
    rotate_block_matrix,
    wrench_projection,
)
from ..typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float64,
    Identifier,
    Int32,
    parse,
    Scalar,
)
from ._stokes_hydrodynamics import (
    _build_resistance_admissibility,
    _evaluate_background_velocities,
    _normalize_pose,
    analyze_resistance_matrix,
    GrandResistanceResult,
    MRSHydrodynamicResistancePlan,
)


type DefectCorrectionWallBackend = Literal[
    "callable-walled-velocity",
    "lbm-immersed",
    "mac-immersed",
]
type WalledVelocitySolver = Callable[[Array, Array, Array], Array]

_HIGHEST = jax.lax.Precision.HIGHEST
_MIN_SHELL_RATIO = 1.1
_MIN_SHELL_DIRECTIONS = 12
_LBM_WARM_START_COSINE_THRESHOLD = 0.8
_LBM_MAX_WARM_START_SLOTS = 16


class _DirectionDim(Dim, minimum=12):
    """Spherical sampling direction axis on the unit sphere."""


class _HistoryDim(Dim, minimum=1):
    """Defect-correction iteration history axis."""


# ---------------------------------------------------------------------------
# Validation and deterministic Fibonacci sphere sampling
# ---------------------------------------------------------------------------


def _validate_real_array(value: ConvertibleToArray, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if (
        jnp.issubdtype(arr.dtype, jnp.bool_)
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or not jnp.issubdtype(arr.dtype, jnp.number)
    ):
        raise TypeError(f"{name} must be real-valued.")
    return arr


def _validate_point_batch(points: ConvertibleToArray, name: str, /) -> Array:
    arr = _validate_real_array(points, name)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"{name} must have shape (count, 3) with count >= 1.")
    return arr


def _validate_positive_float(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float, not bool.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return val


def _validate_positive_scalar(value: ArrayLike, name: str, /) -> Array:
    arr = _validate_real_array(value, name).astype(jnp.float64)
    if arr.shape != ():
        raise ValueError(f"{name} must be a scalar.")
    if not isinstance(arr, jax.core.Tracer):
        val = float(arr)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive.")
    return arr


def _validate_nonnegative_scalar(value: ArrayLike, name: str, /) -> Array:
    arr = _validate_real_array(value, name).astype(jnp.float64)
    if arr.shape != ():
        raise ValueError(f"{name} must be a scalar.")
    if not isinstance(arr, jax.core.Tracer):
        val = float(arr)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    return arr


def fibonacci_sphere_directions(count: int, /) -> Array:
    """Return ``(count, 3)`` deterministic Fibonacci unit vectors on ``S^2``."""
    num = integer(count, "count")
    if num < _MIN_SHELL_DIRECTIONS:
        raise ValueError(f"count must be at least {_MIN_SHELL_DIRECTIONS}; got {num}.")
    indices = np.arange(num, dtype=np.float64) + 0.5
    golden_angle = math.pi * (1.0 + math.sqrt(5.0))
    z = 1.0 - 2.0 * indices / float(num)
    radial = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = golden_angle * indices
    dirs = np.stack((radial * np.cos(phi), radial * np.sin(phi), z), axis=-1)
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    return jnp.asarray(dirs / norms, dtype=jnp.float64)


def _validate_shell_directions(directions: ConvertibleToArray, /) -> Array:
    arr = _validate_real_array(directions, "shell_directions").astype(jnp.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < _MIN_SHELL_DIRECTIONS:
        raise ValueError(
            f"shell_directions must have shape (S, 3) with S >= {_MIN_SHELL_DIRECTIONS}."
        )
    if not isinstance(arr, jax.core.Tracer):
        if not bool(jnp.all(jnp.isfinite(arr))):
            raise ValueError("shell_directions must be finite.")
        norms_host = jnp.linalg.norm(arr, axis=-1)
        if not bool(jnp.all(norms_host > jnp.asarray(0.0, dtype=jnp.float64))):
            raise ValueError("shell_directions must have strictly positive norms.")
    norms = safe_norm(arr)
    return arr / norms[:, None]


def _validate_shell_radius_ratios(
    ratios: Sequence[float],
    polynomial_order: int,
    /,
) -> tuple[float, ...]:
    if isinstance(ratios, (str, bytes)):
        raise TypeError("shell_radius_ratios must be a sequence of real floats.")
    converted: list[float] = []
    for item in ratios:
        if isinstance(item, bool):
            raise TypeError("shell_radius_ratios entries must be real floats, not bool.")
        val = float(item)
        if not math.isfinite(val) or val < _MIN_SHELL_RATIO:
            raise ValueError(
                "shell_radius_ratios entries must be finite and >= "
                f"{_MIN_SHELL_RATIO}; got {val}."
            )
        converted.append(val)
    if len(converted) <= polynomial_order:
        raise ValueError(
            "shell_radius_ratios count must strictly exceed polynomial_order "
            f"({len(converted)} <= {polynomial_order})."
        )
    for idx in range(len(converted) - 1):
        if not converted[idx] < converted[idx + 1]:
            raise ValueError("shell_radius_ratios must be strictly increasing.")
    return tuple(converted)


# ---------------------------------------------------------------------------
# Multi-radius shell specification & Vandermonde/SVD defect extrapolation
# ---------------------------------------------------------------------------


@final
class DefectCorrectionShellSpec(StrictModule, NonTrainableState):
    """Multi-radius concentric sampling shells around a body for defect correction."""

    __strict_contract__ = True

    body_radius_m: float = eqx.field(static=True)
    shell_radius_ratios: tuple[float, ...] = eqx.field(static=True)
    shell_directions: Float64[_DirectionDim, Literal[3]]
    polynomial_order: int = eqx.field(static=True)
    spec_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        body_radius_m: float,
        shell_radius_ratios: Sequence[float] = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0),
        *,
        shell_directions: ConvertibleToArray | None = None,
        num_directions: int = 64,
        polynomial_order: int = 3,
    ) -> None:
        radius = _validate_positive_float(body_radius_m, "body_radius_m")
        order = integer(polynomial_order, "polynomial_order")
        if order < 0:
            raise ValueError("polynomial_order must be nonnegative.")
        ratios = _validate_shell_radius_ratios(shell_radius_ratios, order)
        dirs = (
            fibonacci_sphere_directions(num_directions)
            if shell_directions is None
            else _validate_shell_directions(shell_directions)
        )
        spec_id = canonical_fingerprint(
            {
                "kind": "defect-correction-shell-spec",
                "body_radius_m": radius,
                "shell_radius_ratios": list(ratios),
                "shell_directions": array_tree_fingerprint(dirs),
                "polynomial_order": order,
            }
        )
        self.body_radius_m = radius
        self.shell_radius_ratios = ratios
        self.shell_directions = dirs
        self.polynomial_order = order
        self.spec_id = spec_id

    @property
    def num_shells(self) -> int:
        """Number of concentric spherical sampling shells."""
        return len(self.shell_radius_ratios)

    @property
    def num_directions(self) -> int:
        """Number of unit directions sampled on each shell."""
        return self.shell_directions.shape[0]

    @property
    def shell_radii_m(self) -> tuple[float, ...]:
        """Physical radii ``ratio * body_radius_m`` of all concentric shells."""
        return tuple(self.body_radius_m * ratio for ratio in self.shell_radius_ratios)

    def shell_points(self, center: ConvertibleToArray, /) -> Array:
        """Return ``(M, S, 3)`` world coordinates on all concentric sampling shells."""
        center_arr = _validate_real_array(center, "center")
        if center_arr.shape != (3,):
            raise ValueError("center must have shape (3,).")
        dtype = inexact_result_type(
            jnp.result_type(center_arr.dtype, self.shell_directions.dtype)
        )
        c = center_arr.astype(dtype)
        radii = jnp.asarray(self.shell_radii_m, dtype=dtype)
        dirs = self.shell_directions.astype(dtype)
        offsets = radii[:, None, None] * dirs[None, :, :]
        return c[None, None, :] + offsets


def _extrapolate_wall_velocity_defect_with_status(
    shell_defects: ConvertibleToArray,
    shell_radius_ratios: ConvertibleToArray,
    /,
    *,
    polynomial_order: int = 3,
) -> tuple[Array, Array, Array]:
    order = integer(polynomial_order, "polynomial_order")
    if order < 0:
        raise ValueError("polynomial_order must be nonnegative.")

    defects_raw = _validate_real_array(shell_defects, "shell_defects")
    ratios_raw = _validate_real_array(shell_radius_ratios, "shell_radius_ratios")
    if ratios_raw.ndim != 1 or ratios_raw.shape[0] <= order:
        raise ValueError(
            "shell_radius_ratios must be 1-D with length > polynomial_order "
            f"({order}); got shape {ratios_raw.shape}."
        )
    num_shells = ratios_raw.shape[0]
    if defects_raw.ndim < 2 or defects_raw.shape[0] != num_shells:
        raise ValueError(
            "shell_defects must have rank >= 2 with leading axis matching "
            f"shell_radius_ratios ({num_shells}); got shape {defects_raw.shape}."
        )
    if not isinstance(ratios_raw, jax.core.Tracer):
        if not bool(jnp.all(jnp.isfinite(ratios_raw))) or not bool(
            jnp.all(ratios_raw > jnp.asarray(0.0, dtype=ratios_raw.dtype))
        ):
            raise ValueError("shell_radius_ratios must be finite and strictly positive.")

    dtype = inexact_result_type(jnp.result_type(defects_raw.dtype, ratios_raw.dtype))
    defects = defects_raw.astype(dtype)
    ratios = ratios_raw.astype(dtype)
    trailing_shape = defects.shape[1:]
    num_cols = math.prod(trailing_shape)

    xi = jnp.asarray(1.0, dtype=dtype) / ratios
    powers = jnp.arange(order + 1, dtype=dtype)
    vandermonde = jnp.power(xi[:, None], powers[None, :])
    rhs = defects.reshape((num_shells, num_cols))

    svd_policy = LinearSolvePolicy(
        DenseSVD(),
        differentiation=DifferentiationPolicy("mathematical"),
        failure=FailurePolicy("status"),
    )
    solve_res = solve(
        LeastSquaresProblem(
            DenseLinearOperator(vandermonde),
            problem_id="defect-correction-shell-extrapolation",
        ),
        rhs,
        policy=svd_policy,
    )
    solve_ok = jnp.all(solve_res.successful)
    coeffs = jnp.asarray(solve_res.value, dtype=dtype)
    extrapolated = jnp.sum(coeffs, axis=0).reshape(trailing_shape)
    fitted = jnp.matmul(vandermonde, coeffs, precision=_HIGHEST)
    residual = fitted - rhs
    fit_residual_norm = jnp.sqrt(jnp.sum(residual * residual))
    return extrapolated, fit_residual_norm, solve_ok


def extrapolate_wall_velocity_defect(
    shell_defects: ConvertibleToArray,
    shell_radius_ratios: ConvertibleToArray,
    /,
    *,
    polynomial_order: int = 3,
) -> tuple[Array, Array]:
    """Extrapolate multi-radius wall velocity defect to ``R = a`` via ``DenseSVD``.

    Fits ``Delta u(R) = sum_{k=0}^{p} c_k (a / R)^k`` in ``xi = a / R`` across
    ``M > p`` concentric shells using ``phydrax.linalg.solve`` on
    ``LeastSquaresProblem`` with ``DenseSVD``, then evaluates at ``xi = 1``.

    Args:
        shell_defects: Array of shape ``(M, 3)`` or ``(M, ..., 3)`` (or any
            ``(M, *trailing)`` with ``ndim >= 2``) giving the shell-averaged
            wall velocity defect at each radius ratio.
        shell_radius_ratios: 1-D positive radius ratios ``R_m / a`` of shape ``(M,)``.
        polynomial_order: Maximum power of ``a / R`` in the multipole expansion
            (default ``3`` capturing constant, Stokeslet, stresslet, and dipole).

    Returns:
        ``(delta_u_at_body, fit_residual_norm)`` where ``delta_u_at_body`` has
        shape ``shell_defects.shape[1:]`` and ``fit_residual_norm`` is the
        scalar Euclidean residual norm of the polynomial least-squares fit.
    """
    extrapolated, fit_residual_norm, _ = _extrapolate_wall_velocity_defect_with_status(
        shell_defects,
        shell_radius_ratios,
        polynomial_order=polynomial_order,
    )
    return extrapolated, fit_residual_norm


# ---------------------------------------------------------------------------
# Exact free-space regularized Stokeslet velocity evaluator (chunked)
# ---------------------------------------------------------------------------


def _stokeslet_velocity_chunk(
    targets: Array,
    sources: Array,
    forces: Array,
    blob_radius: Array,
    viscosity: Array,
    /,
) -> Array:
    blocks = _regularized_stokeslet_blocks(targets, sources, blob_radius, viscosity)
    if forces.ndim == 2:
        return ein.contract(
            "enij,nj->ei",
            blocks,
            forces,
            use_blas=False,
            precision=_HIGHEST,
        )
    return ein.contract(
        "enij,njc->eic",
        blocks,
        forces,
        use_blas=False,
        precision=_HIGHEST,
    )


def evaluate_mrs_free_velocity(
    eval_points: ConvertibleToArray,
    source_points: ConvertibleToArray,
    source_forces: ConvertibleToArray,
    viscosity: ArrayLike,
    blob_radius: ArrayLike,
    /,
    *,
    chunk_size: int = 256,
) -> Array:
    """Evaluate exact free-space Cortez regularized Stokeslet velocity ``sum_n S_eps F_n``.

    Chunks evaluations over ``eval_points`` when ``E > chunk_size`` to bound
    peak memory with zero domain truncation or periodic images.
    """
    eval_raw = _validate_point_batch(eval_points, "eval_points")
    src_raw = _validate_point_batch(source_points, "source_points")
    forces_raw = _validate_real_array(source_forces, "source_forces")
    num_sources = src_raw.shape[0]
    if forces_raw.ndim not in (2, 3) or forces_raw.shape[:2] != (num_sources, 3):
        raise ValueError(
            "source_forces must have shape (N, 3) or (N, 3, C) matching source_points; "
            f"got {forces_raw.shape} vs N={num_sources}."
        )
    if forces_raw.ndim == 3 and forces_raw.shape[2] == 0:
        raise ValueError("source_forces trailing batch axis must be non-empty.")

    mu_raw = _validate_positive_scalar(viscosity, "viscosity")
    eps_raw = _validate_nonnegative_scalar(blob_radius, "blob_radius")
    chunk = integer(chunk_size, "chunk_size")
    if chunk < 1:
        raise ValueError("chunk_size must be at least 1.")

    dtype = inexact_result_type(
        jnp.result_type(
            eval_raw.dtype,
            src_raw.dtype,
            forces_raw.dtype,
            mu_raw.dtype,
            eps_raw.dtype,
        )
    )
    eval_arr = eval_raw.astype(dtype)
    src_arr = src_raw.astype(dtype)
    forces_arr = forces_raw.astype(dtype)
    mu = mu_raw.astype(dtype)
    eps = eps_raw.astype(dtype)

    num_eval = eval_arr.shape[0]
    if num_eval <= chunk:
        return _stokeslet_velocity_chunk(eval_arr, src_arr, forces_arr, eps, mu)

    num_chunks = (num_eval + chunk - 1) // chunk
    padded_eval = num_chunks * chunk
    pad_len = padded_eval - num_eval
    if pad_len > 0:
        pad_pts = jnp.broadcast_to(eval_arr[-1:, :], (pad_len, 3))
        eval_padded = jnp.concatenate((eval_arr, pad_pts), axis=0)
    else:
        eval_padded = eval_arr
    eval_chunks = eval_padded.reshape((num_chunks, chunk, 3))

    def _scan_body(_: None, pts_chunk: Array) -> tuple[None, Array]:
        vel_chunk = _stokeslet_velocity_chunk(pts_chunk, src_arr, forces_arr, eps, mu)
        return None, vel_chunk

    _, vel_chunks = jax.lax.scan(_scan_body, None, eval_chunks)
    out_shape = (
        (padded_eval, 3)
        if forces_arr.ndim == 2
        else (padded_eval, 3, forces_arr.shape[2])
    )
    return vel_chunks.reshape(out_shape)[:num_eval]


# ---------------------------------------------------------------------------
# Concrete walled-velocity adapters: Analytical Wall & 3D LBM-IB
# ---------------------------------------------------------------------------


def _wall_image_velocity_chunk(
    wall: AbstractStokesWallKernel3D,
    targets: Array,
    sources: Array,
    forces: Array,
    viscosity: Array,
    /,
) -> Array:
    blocks, _ = wall.image_blocks(targets, sources, viscosity)
    return ein.contract(
        "enij,nj->ei",
        blocks.astype(forces.dtype),
        forces,
        use_blas=False,
        precision=_HIGHEST,
    )


@checked
def make_analytical_wall_velocity_solver(
    wall: AbstractStokesWallKernel3D,
    viscosity: ArrayLike,
    blob_radius: ArrayLike,
    /,
    *,
    chunk_size: int = 256,
) -> WalledVelocitySolver:
    """Create an exact analytical ``S_free + G_wall`` walled-velocity oracle."""
    mu = _validate_positive_scalar(viscosity, "viscosity")
    eps = _validate_nonnegative_scalar(blob_radius, "blob_radius")
    chunk = integer(chunk_size, "chunk_size")
    if chunk < 1:
        raise ValueError("chunk_size must be at least 1.")

    def _solve_analytical_walled(
        force_points_world: Array,
        point_forces_n: Array,
        eval_points_world: Array,
    ) -> Array:
        src = _validate_point_batch(force_points_world, "force_points_world")
        forces = _validate_point_batch(point_forces_n, "point_forces_n")
        evals = _validate_point_batch(eval_points_world, "eval_points_world")
        if forces.shape != src.shape:
            raise ValueError("point_forces_n must match force_points_world shape (N, 3).")
        dtype = inexact_result_type(
            jnp.result_type(src.dtype, forces.dtype, evals.dtype, mu.dtype, eps.dtype)
        )
        src_arr = src.astype(dtype)
        forces_arr = forces.astype(dtype)
        evals_arr = evals.astype(dtype)
        mu_arr = mu.astype(dtype)
        eps_arr = eps.astype(dtype)

        u_free = evaluate_mrs_free_velocity(
            evals_arr,
            src_arr,
            forces_arr,
            mu_arr,
            eps_arr,
            chunk_size=chunk,
        )
        if wall.is_free_space:
            return u_free

        num_eval = evals_arr.shape[0]
        if num_eval <= chunk:
            u_img = _wall_image_velocity_chunk(
                wall, evals_arr, src_arr, forces_arr, mu_arr
            )
            return u_free + u_img

        num_chunks = (num_eval + chunk - 1) // chunk
        padded_eval = num_chunks * chunk
        pad_len = padded_eval - num_eval
        if pad_len > 0:
            pad_pts = jnp.broadcast_to(evals_arr[-1:, :], (pad_len, 3))
            eval_padded = jnp.concatenate((evals_arr, pad_pts), axis=0)
        else:
            eval_padded = evals_arr
        eval_chunks = eval_padded.reshape((num_chunks, chunk, 3))

        def _scan_wall(_: None, pts_chunk: Array) -> tuple[None, Array]:
            return None, _wall_image_velocity_chunk(
                wall, pts_chunk, src_arr, forces_arr, mu_arr
            )

        _, img_chunks = jax.lax.scan(_scan_wall, None, eval_chunks)
        u_img = img_chunks.reshape((padded_eval, 3))[:num_eval]
        return u_free + u_img

    return _solve_analytical_walled


def _spread_cosine_point_forces(
    ib_forcing: ImmersedBoundaryForcingPlan,
    force_points: Array,
    point_forces: Array,
    fluid_mask: Array,
    /,
) -> Array:
    """Spread Lagrangian point forces onto the 3D LBM grid using cosine delta weights."""
    discretization = ib_forcing.discretization
    grid = discretization.grid
    grid_shape = grid.shape
    dtype = force_points.dtype
    cell_size = discretization.cell_size.astype(dtype)
    kernel_radius = jnp.asarray(ib_forcing.kernel_radius, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    pi_val = jnp.asarray(math.pi, dtype=dtype)
    offsets = ib_forcing.stencil_offsets.astype(jnp.int32)

    indices_by_axis: list[Array] = []
    scaled_components: list[Array] = []
    valid = jnp.ones((force_points.shape[0], offsets.shape[0]), dtype=jnp.bool_)
    for axis, (grid_axis, periodic) in enumerate(
        zip(grid.structured_axes, discretization.periodic, strict=True)
    ):
        axis_len = grid_shape[axis]
        coords = grid_axis.coordinates("interval").astype(dtype)
        base = jnp.searchsorted(coords, force_points[:, axis], side="left").astype(
            jnp.int32
        )
        idx = base[:, None] + offsets[None, :, axis]
        if periodic:
            idx = jnp.mod(idx, jnp.asarray(axis_len, dtype=jnp.int32))
        else:
            valid = valid & (
                (idx >= jnp.asarray(0, dtype=jnp.int32))
                & (idx < jnp.asarray(axis_len, dtype=jnp.int32))
            )
            idx = jnp.clip(
                idx,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(axis_len - 1, dtype=jnp.int32),
            )
        diff = coords[idx] - force_points[:, None, axis]
        if periodic:
            length = cell_size * jnp.asarray(float(axis_len), dtype=dtype)
            diff = diff - jnp.round(diff / length) * length
        indices_by_axis.append(idx)
        scaled_components.append(jnp.abs(diff / cell_size))

    scaled = jnp.stack(tuple(scaled_components), axis=-1)
    kernel = jnp.where(
        scaled < kernel_radius,
        (half / kernel_radius) * (one + jnp.cos(pi_val * scaled / kernel_radius)),
        zero,
    )
    strides = (
        jnp.asarray(grid_shape[1] * grid_shape[2], dtype=jnp.int32),
        jnp.asarray(grid_shape[2], dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
    )
    flat_indices = (
        indices_by_axis[0] * strides[0]
        + indices_by_axis[1] * strides[1]
        + indices_by_axis[2] * strides[2]
    )
    flat_mask = fluid_mask.reshape((-1,))
    valid = valid & flat_mask[flat_indices]
    raw = jnp.where(valid, jnp.prod(kernel, axis=-1), zero)
    partition = jnp.sum(raw, axis=-1)
    partition = eqx.error_if(
        partition,
        jnp.any(partition <= zero),
        "Every immersed force point must overlap at least one active fluid cell.",
    )
    weights = raw / partition[:, None]

    num_cells = grid_shape[0] * grid_shape[1] * grid_shape[2]
    cell_volume = cell_size * cell_size * cell_size
    contrib = (weights[:, :, None] * point_forces[:, None, :]).reshape((-1, 3))
    flat_density = (
        jnp.zeros((num_cells, 3), dtype=dtype)
        .at[flat_indices.reshape((-1,))]
        .add(contrib)
        / cell_volume
    )
    return flat_density.reshape((*grid_shape, 3))


_TRILINEAR_CORNERS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 0),
    (0, 1, 1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, 0),
    (1, 1, 1),
)


def _trilinear_axis_weights(
    coord_pts: Array,
    axis_origin: Array,
    axis_len: int,
    periodic: bool,
    dx: Array,
    /,
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    dtype = coord_pts.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    s = (coord_pts - axis_origin) / dx
    if periodic:
        base = jnp.floor(s).astype(jnp.int32)
        frac = s - base.astype(dtype)
        len_i32 = jnp.asarray(axis_len, dtype=jnp.int32)
        i0 = jnp.mod(base, len_i32)
        i1 = jnp.mod(base + jnp.asarray(1, dtype=jnp.int32), len_i32)
    elif axis_len == 1:
        i0 = jnp.zeros((coord_pts.shape[0],), dtype=jnp.int32)
        i1 = i0
        frac = jnp.zeros((coord_pts.shape[0],), dtype=dtype)
    else:
        hi = jnp.asarray(float(axis_len - 1), dtype=dtype)
        s_clamped = jnp.clip(s, zero, hi)
        max_i0 = jnp.asarray(axis_len - 2, dtype=jnp.int32)
        i0 = jnp.minimum(jnp.floor(s_clamped).astype(jnp.int32), max_i0)
        frac = s_clamped - i0.astype(dtype)
        i1 = i0 + jnp.asarray(1, dtype=jnp.int32)
    return (i0, i1), (one - frac, frac)


def _trilinear_interpolate_grid_velocity(
    velocity_field: Array,
    eval_points: Array,
    grid: PreparedTensorGrid,
    periodic: tuple[bool, ...],
    cell_size: Array,
    /,
) -> Array:
    """Trilinearly interpolate a 3D cell-centered velocity field at arbitrary points."""
    dtype = velocity_field.dtype
    pts = eval_points.astype(dtype)
    dx = cell_size.astype(dtype)
    grid_shape = grid.shape

    axis_indices: list[tuple[Array, Array]] = []
    axis_weights: list[tuple[Array, Array]] = []
    for axis in range(3):
        coords = grid.structured_axes[axis].coordinates("interval").astype(dtype)
        idx_pair, weight_pair = _trilinear_axis_weights(
            pts[:, axis], coords[0], grid_shape[axis], periodic[axis], dx
        )
        axis_indices.append(idx_pair)
        axis_weights.append(weight_pair)

    accum = jnp.zeros((pts.shape[0], 3), dtype=dtype)
    for bx, by, bz in _TRILINEAR_CORNERS:
        weight = axis_weights[0][bx] * axis_weights[1][by] * axis_weights[2][bz]
        accum = (
            accum
            + weight[:, None]
            * velocity_field[
                axis_indices[0][bx], axis_indices[1][by], axis_indices[2][bz]
            ]
        )
    return accum


def _with_lbm_force_parameters(
    runtime_parameters: LatticeBoltzmannRuntimeParameters,
    force_parameters: Array,
    /,
) -> LatticeBoltzmannRuntimeParameters:
    return LatticeBoltzmannRuntimeParameters(
        runtime_parameters.kinematic_viscosity,
        force_parameters=force_parameters,
        moving_wall_velocities=runtime_parameters.moving_wall_velocities,
        local_root_solver=runtime_parameters.local_root_solver,
        boundary_parameters=runtime_parameters.boundary_parameters,
    )


def _validate_lbm_adapter_inputs(
    lbm_dynamics: PreparedLatticeBoltzmannDynamics,
    ib_forcing: ImmersedBoundaryForcingPlan,
    fluid_density: ArrayLike,
    step_size: ArrayLike,
    warmup_steps: int,
    warm_start_steps: int,
    fluid_mask: ArrayLike | None,
    target_lattice_acceleration: float,
    /,
) -> tuple[float, float, int, int, Array, float]:
    if lbm_dynamics.discretization.velocity_set.dimension != 3:
        raise ValueError(
            "make_lbm_walled_velocity_solver requires a 3D lattice-Boltzmann dynamics plan."
        )
    if ib_forcing.discretization.prepared_id != lbm_dynamics.discretization.prepared_id:
        raise ValueError(
            "ib_forcing and lbm_dynamics must share the same LatticeBoltzmannDiscretization."
        )
    if lbm_dynamics.method.forcing is None:
        raise ValueError(
            "make_lbm_walled_velocity_solver requires GuoForcingPlan on lbm_dynamics.method."
        )
    if (
        lbm_dynamics.acceleration is None
        or lbm_dynamics.implicit_acceleration is not None
    ):
        raise ValueError(
            "make_lbm_walled_velocity_solver requires an explicit acceleration callback."
        )

    rho_val = float(_validate_positive_scalar(fluid_density, "fluid_density"))
    ref_rho = float(np.asarray(lbm_dynamics.scaling.reference_density))
    if not math.isclose(rho_val, ref_rho, rel_tol=1.0e-12, abs_tol=0.0):
        raise ValueError(
            "fluid_density must match lbm_dynamics.scaling.reference_density."
        )

    dt_val = float(_validate_positive_scalar(step_size, "step_size"))
    ref_dt = float(np.asarray(lbm_dynamics.scaling.time_step))
    if not math.isclose(dt_val, ref_dt, rel_tol=1.0e-12, abs_tol=0.0):
        raise ValueError("step_size must match lbm_dynamics.scaling.time_step.")

    n_warmup = integer(warmup_steps, "warmup_steps")
    n_warm = integer(warm_start_steps, "warm_start_steps")
    if n_warmup < 1 or n_warm < 1:
        raise ValueError("warmup_steps and warm_start_steps must be positive integers.")

    target_accel = _validate_positive_float(
        target_lattice_acceleration, "target_lattice_acceleration"
    )
    if fluid_mask is None:
        active_mask = lbm_dynamics.boundary.geometry.fluid_mask
    else:
        active_mask = jnp.asarray(fluid_mask, dtype=jnp.bool_)
        if active_mask.shape != lbm_dynamics.discretization.grid.shape:
            raise ValueError("fluid_mask must match the LBM grid shape.")
    return rho_val, dt_val, n_warmup, n_warm, active_mask, target_accel


type _LBMWarmStartEntry = tuple[np.ndarray, np.ndarray, Array, float]


def _pose_points_match(cached_points: np.ndarray, force_points: np.ndarray, /) -> bool:
    if cached_points.shape != force_points.shape:
        return False
    scale = max(
        float(np.max(np.abs(cached_points))),
        float(np.max(np.abs(force_points))),
        float(np.finfo(np.float64).tiny),
    )
    return bool(np.max(np.abs(cached_points - force_points)) <= 1.0e-12 * scale)


def _select_lbm_warm_start(
    warm_cache: list[_LBMWarmStartEntry],
    force_points: np.ndarray,
    force_direction: np.ndarray,
    scaled_force_norm: float,
    rest_populations: Array,
    warmup_steps: int,
    warm_start_steps: int,
    /,
) -> tuple[int, Array, Array]:
    """Select pose- and direction-matched linear warm-start state or cold start."""
    best_slot = -1
    best_sim = _LBM_WARM_START_COSINE_THRESHOLD
    for slot_idx, (cached_pts, cached_dir, _, _) in enumerate(warm_cache):
        if _pose_points_match(cached_pts, force_points) and (
            cached_dir.shape == force_direction.shape
        ):
            sim = float(np.dot(cached_dir, force_direction))
            if sim > best_sim:
                best_sim = sim
                best_slot = slot_idx
    if best_slot >= 0:
        _, _, cached_pops, cached_scaled_norm = warm_cache[best_slot]
        scale_ratio = jnp.asarray(
            (scaled_force_norm / cached_scaled_norm) * best_sim,
            dtype=rest_populations.dtype,
        )
        init_pops = rest_populations + scale_ratio * (cached_pops - rest_populations)
        return best_slot, init_pops, jnp.asarray(warm_start_steps, dtype=jnp.int32)
    return -1, rest_populations, jnp.asarray(warmup_steps, dtype=jnp.int32)


def _update_lbm_warm_cache(
    warm_cache: list[_LBMWarmStartEntry],
    slot_index: int,
    entry: _LBMWarmStartEntry,
    /,
) -> None:
    """Update bounded FIFO pose- and direction-matched warm-start cache."""
    if slot_index >= 0:
        warm_cache[slot_index] = entry
    elif len(warm_cache) < _LBM_MAX_WARM_START_SLOTS:
        warm_cache.append(entry)
    else:
        warm_cache.pop(0)
        warm_cache.append(entry)


@eqx.filter_jit
def _advance_lbm_steps(
    lbm_dynamics: PreparedLatticeBoltzmannDynamics,
    runtime_parameters: LatticeBoltzmannRuntimeParameters,
    active_mask: Array,
    dt_arr: Array,
    pops_init: Array,
    physical_accel: Array,
    num_steps: Array,
    /,
) -> tuple[Array, Array]:
    zero_t = jnp.asarray(0.0, dtype=pops_init.dtype)
    zero_vel = jnp.asarray(0.0, dtype=pops_init.dtype)
    step_params = _with_lbm_force_parameters(runtime_parameters, physical_accel)

    def _body(step_idx: int, pops: Array) -> Array:
        step_res = lbm_dynamics.step_detailed(
            jnp.asarray(step_idx, dtype=jnp.int32),
            zero_t,
            pops,
            dt_arr,
            step_params,
        )
        return step_res.accepted_state

    pops_end = jax.lax.fori_loop(
        jnp.asarray(0, dtype=jnp.int32), num_steps, _body, pops_init
    )
    macro = lbm_dynamics.macroscopic_state(zero_t, pops_end, step_params)
    masked_vel = jnp.where(active_mask[..., None], macro.velocity, zero_vel)
    return pops_end, masked_vel


@checked
def make_lbm_walled_velocity_solver(
    lbm_dynamics: PreparedLatticeBoltzmannDynamics,
    ib_forcing: ImmersedBoundaryForcingPlan,
    runtime_parameters: LatticeBoltzmannRuntimeParameters,
    fluid_density: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    warmup_steps: int = 120,
    warm_start_steps: int = 40,
    fluid_mask: ArrayLike | None = None,
    target_lattice_acceleration: float = 1.0e-4,
) -> WalledVelocitySolver:
    """Create a 3D LBM-IB walled-velocity oracle with linear Stokes warm-starting.

    Spreads point forces via cosine regularized delta onto ``lbm_dynamics``,
    rescales into the low-Mach linear Stokes regime, advances with direction-
    matched population warm-starting, and trilinearly interpolates velocity.
    """
    rho_val, dt_val, n_warmup, n_warm, active_mask, target_accel = (
        _validate_lbm_adapter_inputs(
            lbm_dynamics,
            ib_forcing,
            fluid_density,
            step_size,
            warmup_steps,
            warm_start_steps,
            fluid_mask,
            target_lattice_acceleration,
        )
    )
    discretization = lbm_dynamics.discretization
    grid = discretization.grid
    pop_dtype = jnp.dtype(discretization.precision.population_dtype)
    zero_params = _with_lbm_force_parameters(
        runtime_parameters, jnp.zeros((*grid.shape, 3), dtype=pop_dtype)
    )
    rest_populations = lbm_dynamics.initialize_state(
        jnp.asarray(rho_val, dtype=pop_dtype),
        jnp.zeros((3,), dtype=pop_dtype),
        zero_params,
    )
    rho_arr = jnp.asarray(rho_val, dtype=pop_dtype)
    dt_arr = jnp.asarray(dt_val, dtype=pop_dtype)
    warm_cache: list[_LBMWarmStartEntry] = []

    def _solve_lbm_walled(
        force_points_world: Array,
        point_forces_n: Array,
        eval_points_world: Array,
    ) -> Array:
        src = _validate_point_batch(force_points_world, "force_points_world")
        forces = _validate_point_batch(point_forces_n, "point_forces_n")
        evals = _validate_point_batch(eval_points_world, "eval_points_world")
        if forces.shape != src.shape:
            raise ValueError("point_forces_n must match force_points_world shape (N, 3).")
        out_dtype = inexact_result_type(
            jnp.result_type(src.dtype, forces.dtype, evals.dtype)
        )
        force_density = _spread_cosine_point_forces(
            ib_forcing, src.astype(pop_dtype), forces.astype(pop_dtype), active_mask
        )
        accel_raw = force_density / rho_arr
        accel_lat_max = float(
            jnp.max(jnp.abs(lbm_dynamics.scaling.lattice_acceleration(accel_raw)))
        )
        if not math.isfinite(accel_lat_max):
            return jnp.full((evals.shape[0], 3), jnp.nan, dtype=out_dtype)
        if accel_lat_max == 0.0:
            return jnp.zeros((evals.shape[0], 3), dtype=out_dtype)

        force_scale = min(1.0, target_accel / accel_lat_max)
        pts_host = np.asarray(src, dtype=np.float64)
        f_flat = np.asarray(forces, dtype=np.float64).reshape((-1,))
        f_norm = max(float(np.linalg.norm(f_flat)), 1.0e-30)
        f_dir = f_flat / f_norm
        scaled_force_norm = f_norm * force_scale
        best_slot, init_pops, step_count = _select_lbm_warm_start(
            warm_cache,
            pts_host,
            f_dir,
            scaled_force_norm,
            rest_populations,
            n_warmup,
            n_warm,
        )
        scaled_accel = accel_raw * jnp.asarray(force_scale, dtype=pop_dtype)
        final_pops, vel_scaled = _advance_lbm_steps(
            lbm_dynamics,
            runtime_parameters,
            active_mask,
            dt_arr,
            init_pops,
            scaled_accel,
            step_count,
        )
        _update_lbm_warm_cache(
            warm_cache, best_slot, (pts_host, f_dir, final_pops, scaled_force_norm)
        )

        vel_phys = vel_scaled / jnp.asarray(force_scale, dtype=pop_dtype)
        u_eval = _trilinear_interpolate_grid_velocity(
            vel_phys,
            evals.astype(pop_dtype),
            grid,
            discretization.periodic,
            discretization.cell_size,
        )
        return u_eval.astype(out_dtype)

    return _solve_lbm_walled


# ---------------------------------------------------------------------------
# Backend dispatch, admissibility, and ConfinedDefectCorrectionPlan
# ---------------------------------------------------------------------------


def _wall_backend_evidence_id(backend: DefectCorrectionWallBackend, /) -> str:
    match backend:
        case "callable-walled-velocity":
            return "defect-correction-callable-walled-velocity"
        case "lbm-immersed":
            return "defect-correction-lbm-immersed"
        case "mac-immersed":
            return "defect-correction-mac-immersed"
        case _:
            assert_never(backend)


def _evaluate_walled_columns(
    walled_velocity_solver: WalledVelocitySolver,
    source_points_world: Array,
    point_forces_all: Array,
    eval_points_world: Array,
    dtype: jnp.dtype,
    /,
) -> Array:
    num_eval = eval_points_world.shape[0]
    num_cols = point_forces_all.shape[2]
    cols: list[Array] = []
    for col in range(num_cols):
        u_col = jnp.asarray(
            walled_velocity_solver(
                source_points_world,
                point_forces_all[:, :, col],
                eval_points_world,
            ),
            dtype=dtype,
        )
        if u_col.shape != (num_eval, 3):
            raise ValueError(
                "walled_velocity_solver must return shape (E, 3) matching "
                f"eval_points_world; got {u_col.shape} vs {(num_eval, 3)}."
            )
        cols.append(u_col)
    return jnp.stack(tuple(cols), axis=-1)


def _build_defect_correction_admissibility(
    resistance_admissibility: AdmissibilityHeader,
    converged: Array,
    last_active_change: Array,
    rel_history: Array,
    res_history: Array,
    relative_tolerance: float,
    model_id: str,
    evidence_id: str,
    /,
) -> AdmissibilityHeader:
    dtype = rel_history.dtype
    tol = jnp.asarray(relative_tolerance, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    neg_eps = -jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    history_finite = (
        jnp.isfinite(last_active_change)
        & jnp.all(jnp.isfinite(rel_history))
        & jnp.all(jnp.isfinite(res_history))
    )
    raw_margin = tol - last_active_change.astype(dtype)
    conv_margin = jnp.where(
        history_finite,
        jnp.where(
            converged, jnp.maximum(raw_margin, -neg_eps), jnp.minimum(raw_margin, neg_eps)
        ),
        neg_inf,
    )
    conv_reasons = reason_bits_where(history_finite, AdmissibilityReason.NONFINITE) | (
        reason_bits_where(converged, AdmissibilityReason.UNCERTAINTY_UNRESOLVED)
    )
    conv_header = AdmissibilityHeader(
        conv_margin,
        conv_reasons,
        model_id,
        f"{evidence_id}-convergence",
    )
    return combine_admissibility(
        (resistance_admissibility, conv_header),
        model_id,
        evidence_id=evidence_id,
    )


@final
class ConfinedDefectCorrectionResult(StrictModule, NonTrainableState):
    """Confined 6x6 grand resistance result with defect-correction convergence evidence."""

    __strict_contract__ = True

    resistance_result: GrandResistanceResult
    iteration_count: Int32[Scalar]
    converged: Bool[Scalar]
    relative_change_history: Float64[_HistoryDim]
    extrapolation_residuals: Float64[_HistoryDim]
    admissibility: AdmissibilityHeader
    wall_backend: DefectCorrectionWallBackend = eqx.field(static=True)


def _scaled_resistance_rel_change(
    r_cand: Array,
    r_prev: Array,
    scale_mat: Array,
    /,
) -> Array:
    """Dimensionally consistent Frobenius relative change across 6x6 resistance blocks."""
    dtype = r_cand.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    r_scaled = r_cand * scale_mat
    delta_scaled = (r_cand - r_prev) * scale_mat
    r_norm = jnp.sqrt(jnp.sum(r_scaled * r_scaled))
    has_norm = r_norm > zero
    safe_r_norm = domain_guard(has_norm, r_norm, one)
    return jnp.where(
        jnp.isfinite(r_norm) & has_norm,
        jnp.sqrt(jnp.sum(delta_scaled * delta_scaled)) / safe_r_norm,
        inf,
    )


@final
class ConfinedDefectCorrectionPlan(StrictModule, NonTrainableState):
    """Multi-radius shell defect correction coupling free-space MRS to any walled solver."""

    __strict_contract__ = True

    mrs_plan: MRSHydrodynamicResistancePlan
    shell_spec: DefectCorrectionShellSpec
    under_relaxation: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    wall_backend: DefectCorrectionWallBackend = eqx.field(static=True)
    plan_id: Identifier = eqx.field(static=True)

    @checked
    def __init__(
        self,
        mrs_plan: MRSHydrodynamicResistancePlan,
        shell_spec: DefectCorrectionShellSpec,
        /,
        *,
        under_relaxation: float = 0.4,
        max_iterations: int = 12,
        relative_tolerance: float = 1.0e-3,
        wall_backend: DefectCorrectionWallBackend = "callable-walled-velocity",
        plan_id: str | None = None,
    ) -> None:
        if not mrs_plan.wall.is_free_space:
            raise ValueError(
                "ConfinedDefectCorrectionPlan requires a free-space "
                "MRSHydrodynamicResistancePlan (mrs_plan.wall.is_free_space == True) "
                "to prevent double-counting wall images."
            )
        alpha = _validate_positive_float(under_relaxation, "under_relaxation")
        if alpha > 1.0:
            raise ValueError(f"under_relaxation must lie in (0, 1]; got {alpha}.")
        max_iter = integer(max_iterations, "max_iterations")
        if max_iter < 1:
            raise ValueError("max_iterations must be at least 1.")
        rel_tol = _validate_positive_float(relative_tolerance, "relative_tolerance")
        backend_ = parse(wall_backend, DefectCorrectionWallBackend, "wall_backend")

        generated = canonical_fingerprint(
            {
                "kind": "confined-defect-correction-plan",
                "mrs_plan": mrs_plan.plan_id,
                "shell_spec": shell_spec.spec_id,
                "under_relaxation": alpha,
                "max_iterations": max_iter,
                "relative_tolerance": rel_tol,
                "wall_backend": backend_,
            }
        )
        self.mrs_plan = mrs_plan
        self.shell_spec = shell_spec
        self.under_relaxation = alpha
        self.max_iterations = max_iter
        self.relative_tolerance = rel_tol
        self.wall_backend = backend_
        self.plan_id = (
            generated if plan_id is None else canonical_identifier(plan_id, "plan_id")
        )

    def _to_point_forces(
        self,
        solved_forces: Array,
        cell_areas: Array,
        num_nodes: int,
        num_rhs: int,
        /,
    ) -> Array:
        reshaped = solved_forces.reshape((num_nodes, 3, num_rhs))
        match self.mrs_plan.formulation:
            case "separated-quadrature":
                return reshaped * cell_areas[:, None, None]
            case "point-force":
                return reshaped
            case _:
                assert_never(self.mrs_plan.formulation)

    def _source_points_and_wrench(
        self,
        force_pts_w: Array,
        centroids_w: Array,
        cell_areas: Array,
        modes_w: Array,
        pos: Array,
        /,
    ) -> tuple[Array, Array]:
        match self.mrs_plan.formulation:
            case "separated-quadrature":
                return centroids_w, wrench_projection(centroids_w, cell_areas, pos)
            case "point-force":
                return force_pts_w, modes_w
            case _:
                assert_never(self.mrs_plan.formulation)

    def _prepare_world_free_system(
        self,
        pos: Array,
        rot: Array,
        dtype: jnp.dtype,
        background_velocity_fn: Callable[[Array], Array] | None,
        geometry: CompiledGeometry | None,
        /,
    ) -> tuple[
        PreparedLinearSolve,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        cached = self.mrs_plan.body_cache.evaluate(geometry)
        rot_t = jnp.swapaxes(rot, -1, -2)
        ref_b = cached.reference_center.astype(dtype)
        force_pts_w = pos[None, :] + jnp.matmul(
            cached.force_points.astype(dtype) - ref_b[None, :],
            rot_t,
            precision=_HIGHEST,
        )
        centroids_w = pos[None, :] + jnp.matmul(
            cached.cell_centroids.astype(dtype) - ref_b[None, :],
            rot_t,
            precision=_HIGHEST,
        )
        cell_areas = cached.cell_areas.astype(dtype)
        mu = self.mrs_plan.viscosity.astype(dtype)
        eps = cached.blob_radius.astype(dtype)
        num_nodes = force_pts_w.shape[0]

        a_free_w = rotate_block_matrix(cached.free_matrix.astype(dtype), rot)
        lu_policy = LinearSolvePolicy(
            DenseLU(),
            differentiation=DifferentiationPolicy("mathematical"),
            derivative_solve=LinearDerivativeSolvePolicy(route="primal-factors"),
            failure=FailurePolicy("status"),
        )
        prepared_free = prepare(
            LinearSystem(
                DenseLinearOperator(a_free_w),
                problem_id=f"defect-free-{self.plan_id[:16]}",
            ),
            lu_policy,
        )
        modes_w = rigid_velocity_modes(force_pts_w, pos)
        if background_velocity_fn is None:
            u_body = modes_w
        else:
            u_bg_w = _evaluate_background_velocities(
                background_velocity_fn, force_pts_w, dtype
            ).reshape((3 * num_nodes, 1))
            u_body = jnp.concatenate((modes_w, u_bg_w), axis=1)
        source_pts_w, wrench_w = self._source_points_and_wrench(
            force_pts_w, centroids_w, cell_areas, modes_w, pos
        )
        return (
            prepared_free,
            u_body,
            force_pts_w,
            source_pts_w,
            wrench_w,
            cell_areas,
            mu,
            eps,
            cached.solve_ok,
        )

    def _finalize_confined_result(
        self,
        pos: Array,
        proj_final: Array,
        has_background: bool,
        dtype: jnp.dtype,
        linear_ok: Array,
        last_solve: LinearSolveResult,
        iteration_count: Array,
        last_active_change: Array,
        rel_changes: list[Array],
        fit_residuals: list[Array],
        converged_arr: Array,
        /,
    ) -> ConfinedDefectCorrectionResult:
        r_final = proj_final[:, :6]
        bg_wrench = proj_final[:, 6] if has_background else jnp.zeros((6,), dtype=dtype)
        analysis = analyze_resistance_matrix(
            r_final, symmetry_tolerance=self.mrs_plan.symmetry_tolerance
        )
        evidence_id = _wall_backend_evidence_id(self.wall_backend)
        res_adm = _build_resistance_admissibility(
            analysis,
            symmetry_tolerance=self.mrs_plan.symmetry_tolerance,
            linear_ok=linear_ok,
            extra_admissibility=None,
            model_id=self.plan_id,
            evidence_id=evidence_id,
        )
        resistance_result = GrandResistanceResult(
            resistance_6x6=r_final,
            background_wrench_6=bg_wrench,
            reference_center=pos,
            symmetry_defect=analysis.symmetry_defect,
            min_eigenvalue=analysis.min_eigenvalue,
            condition_number=analysis.condition_number,
            is_spd=analysis.is_spd,
            includes_lubrication=self.mrs_plan.includes_lubrication,
            linear_result=last_solve,
            admissibility=res_adm,
        )
        rel_history = jnp.stack(tuple(rel_changes), axis=0).astype(jnp.float64)
        res_history = jnp.stack(tuple(fit_residuals), axis=0).astype(jnp.float64)
        dc_adm = _build_defect_correction_admissibility(
            res_adm,
            converged_arr,
            last_active_change,
            rel_history,
            res_history,
            self.relative_tolerance,
            self.plan_id,
            evidence_id,
        )
        return ConfinedDefectCorrectionResult(
            resistance_result=resistance_result,
            iteration_count=iteration_count.astype(jnp.int32),
            converged=converged_arr.astype(jnp.bool_),
            relative_change_history=rel_history,
            extrapolation_residuals=res_history,
            admissibility=dc_adm,
            wall_backend=self.wall_backend,
        )

    def _compute_shell_defect_rhs(
        self,
        f_cur: Array,
        cell_areas: Array,
        source_pts_w: Array,
        eval_flat: Array,
        mu: Array,
        eps: Array,
        walled_velocity_solver: WalledVelocitySolver,
        shell_normals_b: Array,
        ratios_arr: Array,
        rel_nodes_b: Array,
        num_nodes: int,
        num_rhs: int,
        dtype: jnp.dtype,
        /,
    ) -> tuple[Array, Array, Array]:
        num_shells = self.shell_spec.num_shells
        num_dirs = self.shell_spec.num_directions
        point_forces_all = self._to_point_forces(f_cur, cell_areas, num_nodes, num_rhs)
        u_free_all = evaluate_mrs_free_velocity(
            eval_flat, source_pts_w, point_forces_all, mu, eps
        )
        u_walled_all = _evaluate_walled_columns(
            walled_velocity_solver,
            source_pts_w,
            point_forces_all,
            eval_flat,
            dtype,
        )
        shell_diff = (u_walled_all - u_free_all).reshape(
            (num_shells, num_dirs, 3, num_rhs)
        )
        shell_mean = jnp.mean(shell_diff, axis=1)
        # Faxen rotational curl dipole: a * omega_shell = (3 / (2 * R/a)) * <n x du>
        cross_n_du = jnp.cross(shell_normals_b, shell_diff, axis=2)
        shell_rot_vel = (
            jnp.asarray(1.5, dtype=dtype) / ratios_arr[:, None, None]
        ) * jnp.mean(cross_n_du, axis=1)
        shell_moments = jnp.stack((shell_mean, shell_rot_vel), axis=1)
        extrap_moments, fit_res, extrap_ok = (
            _extrapolate_wall_velocity_defect_with_status(
                shell_moments,
                ratios_arr,
                polynomial_order=self.shell_spec.polynomial_order,
            )
        )
        delta_u_body = extrap_moments[0]
        delta_v_rot_body = extrap_moments[1]
        rot_vel_b = jnp.broadcast_to(
            delta_v_rot_body[None, :, :], (num_nodes, 3, num_rhs)
        )
        node_rot_defect = jnp.cross(rot_vel_b, rel_nodes_b, axis=1)
        defect_rhs = (delta_u_body[None, :, :] + node_rot_defect).reshape(
            (3 * num_nodes, num_rhs)
        )
        return defect_rhs, fit_res, extrap_ok

    @checked
    def solve_confined_resistance(
        self,
        position: ConvertibleToArray,
        orientation: ConvertibleToArray,
        walled_velocity_solver: WalledVelocitySolver,
        /,
        *,
        background_velocity_fn: Callable[[Array], Array] | None = None,
        geometry: CompiledGeometry | None = None,
    ) -> ConfinedDefectCorrectionResult:
        """Compute confined 6x6 grand resistance via multi-radius shell defect correction."""
        pos, rot, dtype = _normalize_pose(
            position, orientation, self.mrs_plan.viscosity.dtype
        )
        (
            prepared_free,
            u_body,
            force_pts_w,
            source_pts_w,
            wrench_w,
            cell_areas,
            mu,
            eps,
            cache_ok,
        ) = self._prepare_world_free_system(
            pos, rot, dtype, background_velocity_fn, geometry
        )
        num_nodes = source_pts_w.shape[0]
        num_rhs = u_body.shape[1]

        last_solve: LinearSolveResult = solve(prepared_free, u_body)
        f_cur = jnp.asarray(last_solve.value, dtype=dtype)
        proj_cur = force_sums(wrench_w, f_cur, block_depth=self.mrs_plan.block_depth)
        r_prev = proj_cur[:, :6]
        linear_ok = cache_ok & jnp.all(last_solve.successful)

        shell_pts = self.shell_spec.shell_points(pos).astype(dtype)
        num_shells = self.shell_spec.num_shells
        num_dirs = self.shell_spec.num_directions
        eval_flat = shell_pts.reshape((num_shells * num_dirs, 3))
        ratios_arr = jnp.asarray(self.shell_spec.shell_radius_ratios, dtype=dtype)
        shell_normals_b = jnp.broadcast_to(
            self.shell_spec.shell_directions.astype(dtype)[None, :, :, None],
            (num_shells, num_dirs, 3, num_rhs),
        )
        inv_a = jnp.asarray(1.0 / self.shell_spec.body_radius_m, dtype=dtype)
        rel_nodes_b = jnp.broadcast_to(
            ((force_pts_w - pos[None, :]) * inv_a)[:, :, None],
            (num_nodes, 3, num_rhs),
        )
        scale_vec = jnp.asarray((1.0, 1.0, 1.0, inv_a, inv_a, inv_a), dtype=dtype)
        scale_mat = scale_vec[:, None] * scale_vec[None, :]

        alpha = jnp.asarray(self.under_relaxation, dtype=dtype)
        one_minus_alpha = jnp.asarray(1.0 - self.under_relaxation, dtype=dtype)
        tol = jnp.asarray(self.relative_tolerance, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        zero_i32 = jnp.asarray(0, dtype=jnp.int32)
        one_i32 = jnp.asarray(1, dtype=jnp.int32)

        rel_changes: list[Array] = []
        fit_residuals: list[Array] = []
        converged_arr = jnp.asarray(False, dtype=jnp.bool_)
        iter_count = zero_i32
        last_active_change = jnp.asarray(jnp.inf, dtype=dtype)

        for _ in range(self.max_iterations):
            active = ~converged_arr
            defect_rhs, fit_res, extrap_ok = self._compute_shell_defect_rhs(
                f_cur,
                cell_areas,
                source_pts_w,
                eval_flat,
                mu,
                eps,
                walled_velocity_solver,
                shell_normals_b,
                ratios_arr,
                rel_nodes_b,
                num_nodes,
                num_rhs,
                dtype,
            )
            cand_solve = solve(prepared_free, u_body - defect_rhs)
            f_raw = jnp.asarray(cand_solve.value, dtype=dtype)
            cand_linear_ok = linear_ok & jnp.all(cand_solve.successful) & extrap_ok
            f_cand = one_minus_alpha * f_cur + alpha * f_raw

            proj_cand = force_sums(
                wrench_w, f_cand, block_depth=self.mrs_plan.block_depth
            )
            r_cand = proj_cand[:, :6]
            rel_change = _scaled_resistance_rel_change(r_cand, r_prev, scale_mat)

            f_cur = jnp.where(active, f_cand, f_cur)
            proj_cur = jnp.where(active, proj_cand, proj_cur)
            r_prev = jnp.where(active, r_cand, r_prev)
            linear_ok = jnp.where(active, cand_linear_ok, linear_ok)
            last_solve = jax.tree.map(
                lambda new, old: jnp.where(active, new, old), cand_solve, last_solve
            )
            rel_changes.append(jnp.where(active, rel_change, zero))
            fit_residuals.append(jnp.where(active, fit_res, zero))
            last_active_change = jnp.where(active, rel_change, last_active_change)
            iter_count = iter_count + jnp.where(active, one_i32, zero_i32)
            step_converged = jnp.isfinite(rel_change) & (rel_change < tol)
            converged_arr = converged_arr | (active & step_converged)

        return self._finalize_confined_result(
            pos,
            proj_cur,
            background_velocity_fn is not None,
            dtype,
            linear_ok,
            last_solve,
            iter_count,
            last_active_change,
            rel_changes,
            fit_residuals,
            converged_arr,
        )


__all__ = [
    "ConfinedDefectCorrectionPlan",
    "ConfinedDefectCorrectionResult",
    "DefectCorrectionShellSpec",
    "DefectCorrectionWallBackend",
    "WalledVelocitySolver",
    "evaluate_mrs_free_velocity",
    "extrapolate_wall_velocity_defect",
    "fibonacci_sphere_directions",
    "make_analytical_wall_velocity_solver",
    "make_lbm_walled_velocity_solver",
]
