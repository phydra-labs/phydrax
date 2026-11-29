#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    ArraySpace,
    DiagonalPreconditioner,
    FailurePolicy,
    FunctionLinearOperator,
    GMRES,
    LinearSolvePolicy,
    LinearSystem,
    PreconditioningPolicy,
    solve as linalg_solve,
    TolerancePolicy,
)
from ...sparse import EdgeRelation, RelationExecutionPlan, RelationExecutionState
from ._core import ParticleDiscretization
from ._free_surface import detect_free_surface, FreeSurfaceDetectionPlan
from ._neighborhood import (
    AbstractPreparedParticleNeighborhood,
    ParticleNeighborhoodState,
)
from ._pairwise import particle_pair_geometry, ParticlePairGeometry
from ._precision import (
    ParticleAccumulation,
    ParticleExecutionPolicy,
    ParticlePrecisionPolicy,
)
from ._qualification import (
    particle_constraint_residuals,
    ParticleConstraintResiduals,
    ParticleQualificationProfile,
)
from ._smoothing import AbstractSPHSmoothingKernel
from ._sph_operators import sph_summation_density


@final
class _IISPHPrecomputedGeometry(StrictModule):
    neighborhood: ParticleNeighborhoodState
    geometry: ParticlePairGeometry
    grad_w: Array
    valid: Array
    density: Array
    wall_grad_sum: Array
    wall_velocity_flux: Array
    d_ii: Array
    diagonal_base: Array
    scatter: RelationExecutionState | None


def _prepare_endpoint_scatter(
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    *,
    size: int,
) -> RelationExecutionState | None:
    route_count = left_indices.shape[0]
    if route_count == 0:
        return None
    endpoint_indices = jnp.stack((left_indices, right_indices), axis=1).reshape((-1,))
    endpoint_valid = jnp.broadcast_to(valid[:, None], (route_count, 2)).reshape((-1,))
    relation = EdgeRelation(
        jnp.arange(2 * route_count, dtype=jnp.int32),
        endpoint_indices,
        source_size=2 * route_count,
        target_size=size,
        valid=endpoint_valid,
    )
    return RelationExecutionPlan().prepare(relation)


def _scatter_endpoints_sum(
    left_indices: Array,
    right_indices: Array,
    left_values: Array,
    right_values: Array,
    valid: Array,
    *,
    size: int,
    accumulation: ParticleAccumulation,
    scatter: RelationExecutionState | None = None,
) -> Array:
    route_count = left_values.shape[0]
    if route_count == 0:
        return jnp.zeros((size,) + left_values.shape[1:], dtype=left_values.dtype)
    mask = valid.reshape(valid.shape + (1,) * (left_values.ndim - 1))
    zero = jnp.asarray(0.0, dtype=left_values.dtype)
    left = jnp.where(mask, left_values, zero)
    right = jnp.where(mask, right_values, zero)
    endpoint_values = jnp.stack((left, right), axis=1).reshape(
        (2 * route_count,) + left.shape[1:]
    )
    execution = (
        _prepare_endpoint_scatter(left_indices, right_indices, valid, size=size)
        if scatter is None
        else scatter
    )
    if execution is None:
        return jnp.zeros((size,) + left_values.shape[1:], dtype=left_values.dtype)
    result, _ = execution.reduce(
        endpoint_values,
        accumulation=accumulation,
        output="dense",
    )
    return result


def _pressure_acceleration_from_arrays(
    masses: Array,
    density: Array,
    pressure: Array,
    left_indices: Array,
    right_indices: Array,
    grad_w: Array,
    valid: Array,
    wall_grad_sum: Array,
    *,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    accumulation_dtype: str,
    output_dtype: str,
    scatter: RelationExecutionState | None = None,
) -> Array:
    masses_ = jnp.asarray(masses, dtype=evaluation_dtype)
    density_ = jnp.asarray(density, dtype=evaluation_dtype)
    pressure_ = jnp.asarray(pressure, dtype=evaluation_dtype)
    grad_w_ = jnp.asarray(grad_w, dtype=evaluation_dtype)
    wall_grad_ = jnp.asarray(wall_grad_sum, dtype=evaluation_dtype)
    safe_rho = jnp.where(density_ > 0.0, density_, 1.0)
    inv_rho_sq = jnp.where(density_ > 0.0, 1.0 / (safe_rho * safe_rho), 0.0)
    coefficient = (
        pressure_[left_indices] * inv_rho_sq[left_indices]
        + pressure_[right_indices] * inv_rho_sq[right_indices]
    )
    pair_gradient = (
        masses_[left_indices, None]
        * masses_[right_indices, None]
        * coefficient[:, None]
        * grad_w_
    ).astype(accumulation_dtype)
    fluid_gradient = _scatter_endpoints_sum(
        left_indices,
        right_indices,
        pair_gradient,
        -pair_gradient,
        valid,
        size=particle_count,
        accumulation=accumulation,
        scatter=scatter,
    ).astype(output_dtype)
    fluid_accel = -fluid_gradient / jnp.asarray(masses_, dtype=output_dtype)[:, None]
    wall_accel = (-(pressure_ * inv_rho_sq)[:, None] * wall_grad_).astype(output_dtype)
    return fluid_accel + wall_accel


def _density_rate_from_arrays(
    masses: Array,
    velocity: Array,
    left_indices: Array,
    right_indices: Array,
    grad_w: Array,
    valid: Array,
    wall_grad_sum: Array,
    wall_velocity_flux: Array,
    *,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    output_dtype: str,
    scatter: RelationExecutionState | None = None,
) -> Array:
    masses_ = jnp.asarray(masses, dtype=evaluation_dtype)
    velocity_ = jnp.asarray(velocity, dtype=evaluation_dtype)
    grad_w_ = jnp.asarray(grad_w, dtype=evaluation_dtype)
    wall_grad_ = jnp.asarray(wall_grad_sum, dtype=evaluation_dtype)
    wall_flux_ = jnp.asarray(wall_velocity_flux, dtype=evaluation_dtype)
    velocity_difference = velocity_[left_indices] - velocity_[right_indices]
    pair_rate = jnp.sum(velocity_difference * grad_w_, axis=-1)
    fluid_rate = _scatter_endpoints_sum(
        left_indices,
        right_indices,
        masses_[right_indices] * pair_rate,
        masses_[left_indices] * pair_rate,
        valid,
        size=particle_count,
        accumulation=accumulation,
        scatter=scatter,
    ).astype(output_dtype)
    wall_rate = (jnp.sum(velocity_ * wall_grad_, axis=-1) - wall_flux_).astype(
        output_dtype
    )
    return fluid_rate + wall_rate


def _iisph_action_arrays(
    pressure: Array,
    masses: Array,
    density: Array,
    grad_w: Array,
    wall_grad_sum: Array,
    step_size: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    *,
    compressibility_scale: float,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    accumulation_dtype: str,
    output_dtype: str,
    scatter: RelationExecutionState | None = None,
) -> Array:
    accel = _pressure_acceleration_from_arrays(
        masses,
        density,
        pressure,
        left_indices,
        right_indices,
        grad_w,
        valid,
        wall_grad_sum,
        particle_count=particle_count,
        accumulation=accumulation,
        evaluation_dtype=evaluation_dtype,
        accumulation_dtype=accumulation_dtype,
        output_dtype=output_dtype,
        scatter=scatter,
    )
    zero_flux = jnp.zeros((particle_count,), dtype=accel.dtype)
    density_rate = _density_rate_from_arrays(
        masses,
        accel,
        left_indices,
        right_indices,
        grad_w,
        valid,
        wall_grad_sum,
        zero_flux,
        particle_count=particle_count,
        accumulation=accumulation,
        evaluation_dtype=evaluation_dtype,
        output_dtype=output_dtype,
        scatter=scatter,
    )
    dt = jnp.asarray(step_size, dtype=density_rate.dtype)
    ap = dt**2 * density_rate
    if compressibility_scale != 0.0:
        ap = ap - jnp.asarray(compressibility_scale, dtype=ap.dtype) * jnp.asarray(
            pressure, dtype=ap.dtype
        )
    return ap


def _iisph_transpose_action_arrays(
    vector: Array,
    masses: Array,
    density: Array,
    grad_w: Array,
    wall_grad_sum: Array,
    step_size: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    *,
    compressibility_scale: float,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    accumulation_dtype: str,
    output_dtype: str,
    scatter: RelationExecutionState | None = None,
) -> Array:
    """Exact algebraic transpose A_eff^T v = D A D^{-1} v - kappa v, D = diag(m / rho^2)."""
    masses_ = jnp.asarray(masses, dtype=evaluation_dtype)
    density_ = jnp.asarray(density, dtype=evaluation_dtype)
    vector_ = jnp.asarray(vector, dtype=evaluation_dtype)
    grad_w_ = jnp.asarray(grad_w, dtype=evaluation_dtype)
    wall_grad_ = jnp.asarray(wall_grad_sum, dtype=evaluation_dtype)
    safe_rho = jnp.where(density_ > 0.0, density_, 1.0)
    inv_rho_sq = jnp.where(density_ > 0.0, 1.0 / (safe_rho * safe_rho), 0.0)
    scaled = jnp.where(density_ > 0.0, vector_ / masses_, 0.0)
    coefficient = scaled[left_indices] + scaled[right_indices]
    pair_gradient = (
        masses_[left_indices, None]
        * masses_[right_indices, None]
        * coefficient[:, None]
        * grad_w_
    ).astype(accumulation_dtype)
    fluid_gradient = _scatter_endpoints_sum(
        left_indices,
        right_indices,
        pair_gradient,
        -pair_gradient,
        valid,
        size=particle_count,
        accumulation=accumulation,
        scatter=scatter,
    ).astype(output_dtype)
    fluid_accel = -fluid_gradient / jnp.asarray(masses_, dtype=output_dtype)[:, None]
    wall_accel = (-scaled[:, None] * wall_grad_).astype(output_dtype)
    accel = fluid_accel + wall_accel
    zero_flux = jnp.zeros((particle_count,), dtype=accel.dtype)
    density_rate = _density_rate_from_arrays(
        masses,
        accel,
        left_indices,
        right_indices,
        grad_w,
        valid,
        wall_grad_sum,
        zero_flux,
        particle_count=particle_count,
        accumulation=accumulation,
        evaluation_dtype=evaluation_dtype,
        output_dtype=output_dtype,
        scatter=scatter,
    )
    dt = jnp.asarray(step_size, dtype=density_rate.dtype)
    d_scale = (masses_ * inv_rho_sq).astype(density_rate.dtype)
    result = d_scale * (dt**2 * density_rate)
    if compressibility_scale != 0.0:
        result = result - jnp.asarray(
            compressibility_scale, dtype=result.dtype
        ) * jnp.asarray(vector, dtype=result.dtype)
    return result


def _iisph_diagonal_arrays(
    masses: Array,
    density: Array,
    grad_w: Array,
    wall_grad_sum: Array,
    step_size: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    *,
    compressibility_scale: float,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    output_dtype: str,
    scatter: RelationExecutionState | None = None,
) -> tuple[Array, Array]:
    masses_ = jnp.asarray(masses, dtype=evaluation_dtype)
    density_ = jnp.asarray(density, dtype=evaluation_dtype)
    grad_w_ = jnp.asarray(grad_w, dtype=evaluation_dtype)
    wall_grad_ = jnp.asarray(wall_grad_sum, dtype=evaluation_dtype)
    safe_rho = jnp.where(density_ > 0.0, density_, 1.0)
    inv_rho_sq = jnp.where(density_ > 0.0, 1.0 / (safe_rho * safe_rho), 0.0)
    fluid_grad_sum = _scatter_endpoints_sum(
        left_indices,
        right_indices,
        masses_[right_indices, None] * grad_w_,
        -masses_[left_indices, None] * grad_w_,
        valid,
        size=particle_count,
        accumulation=accumulation,
        scatter=scatter,
    )
    total_grad_sum = fluid_grad_sum + wall_grad_
    d_ii = -inv_rho_sq[:, None] * total_grad_sum
    grad_sq = jnp.sum(grad_w_ * grad_w_, axis=-1)
    # Exact Ihmsen (2014) diagonal:
    # a_ii = dt^2 * [ sum_j m_j (d_ii - d_ji) . gradW_ij + sum_k psi_k d_ii . gradW_ik ]
    #      = -(dt^2 / rho_i^2) * [ ||sum_j m_j gradW_ij + g_i^w||^2 + m_i sum_j m_j ||gradW_ij||^2 ] <= 0
    sum_m_grad_sq = _scatter_endpoints_sum(
        left_indices,
        right_indices,
        masses_[right_indices] * grad_sq,
        masses_[left_indices] * grad_sq,
        valid,
        size=particle_count,
        accumulation=accumulation,
        scatter=scatter,
    )
    diagonal_base = -inv_rho_sq * (
        jnp.sum(total_grad_sum * total_grad_sum, axis=-1) + masses_ * sum_m_grad_sq
    )
    dt = jnp.asarray(step_size, dtype=evaluation_dtype)
    diagonal = dt**2 * diagonal_base - jnp.asarray(
        compressibility_scale, dtype=evaluation_dtype
    )
    return d_ii.astype(output_dtype), diagonal.astype(output_dtype)


def _diagonal_tolerance(
    step_size: Array,
    smoothing_length: float,
    compressibility_scale: float,
    dtype: Any,
    /,
) -> Array:
    dt = jnp.asarray(step_size, dtype=dtype)
    h = jnp.asarray(smoothing_length, dtype=dtype)
    scale = jnp.maximum(
        dt**2 / jnp.maximum(h**2, jnp.asarray(1e-30, dtype=dtype)),
        jnp.asarray(compressibility_scale, dtype=dtype),
    )
    return jnp.maximum(
        jnp.asarray(100.0, dtype=dtype) * jnp.finfo(dtype).eps * scale,
        jnp.finfo(dtype).tiny,
    )


@functools.partial(
    jax.custom_vjp, nondiff_argnums=(12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
)
def _solve_iisph_pressure_lcp(
    source: Array,
    masses: Array,
    density: Array,
    grad_w: Array,
    wall_grad_sum: Array,
    step_size: Array,
    initial_pressure: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    surface_mask: Array,
    active_mask: Array,
    maximum_iterations: int,
    relaxation: float,
    compressibility_scale: float,
    maximum_pressure: float | None,
    smoothing_length: float,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    accumulation_dtype: str,
    output_dtype: str,
) -> Array:
    scatter = _prepare_endpoint_scatter(
        left_indices, right_indices, valid, size=particle_count
    )
    _, diagonal = _iisph_diagonal_arrays(
        masses,
        density,
        grad_w,
        wall_grad_sum,
        step_size,
        left_indices,
        right_indices,
        valid,
        compressibility_scale=compressibility_scale,
        particle_count=particle_count,
        accumulation=accumulation,
        evaluation_dtype=evaluation_dtype,
        output_dtype=output_dtype,
        scatter=scatter,
    )
    diag_tol = _diagonal_tolerance(
        step_size, smoothing_length, compressibility_scale, diagonal.dtype
    )
    solvable = active_mask & ~surface_mask & (jnp.abs(diagonal) > diag_tol)
    safe_diagonal = jnp.where(solvable, diagonal, -1.0)
    omega = jnp.asarray(relaxation, dtype=diagonal.dtype)

    def body(_: Array, pressure: Array) -> Array:
        ap = _iisph_action_arrays(
            pressure,
            masses,
            density,
            grad_w,
            wall_grad_sum,
            step_size,
            left_indices,
            right_indices,
            valid,
            compressibility_scale=compressibility_scale,
            particle_count=particle_count,
            accumulation=accumulation,
            evaluation_dtype=evaluation_dtype,
            accumulation_dtype=accumulation_dtype,
            output_dtype=output_dtype,
            scatter=scatter,
        )
        off_diagonal = ap - diagonal * pressure
        jacobi = (source - off_diagonal) / safe_diagonal
        updated = (1.0 - omega) * pressure + omega * jacobi
        updated = jnp.maximum(updated, 0.0)
        if maximum_pressure is not None:
            updated = jnp.minimum(
                updated, jnp.asarray(maximum_pressure, dtype=updated.dtype)
            )
        return jnp.where(solvable, updated, 0.0)

    p0 = jnp.where(solvable, jnp.maximum(initial_pressure, 0.0), 0.0)
    if maximum_pressure is not None:
        p0 = jnp.minimum(p0, jnp.asarray(maximum_pressure, dtype=p0.dtype))
    return jax.lax.fori_loop(0, maximum_iterations, body, p0)


def _solve_iisph_pressure_lcp_fwd(
    source: Array,
    masses: Array,
    density: Array,
    grad_w: Array,
    wall_grad_sum: Array,
    step_size: Array,
    initial_pressure: Array,
    left_indices: Array,
    right_indices: Array,
    valid: Array,
    surface_mask: Array,
    active_mask: Array,
    maximum_iterations: int,
    relaxation: float,
    compressibility_scale: float,
    maximum_pressure: float | None,
    smoothing_length: float,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    accumulation_dtype: str,
    output_dtype: str,
) -> tuple[Array, tuple[Array, ...]]:
    pressure = _solve_iisph_pressure_lcp(
        source,
        masses,
        density,
        grad_w,
        wall_grad_sum,
        step_size,
        initial_pressure,
        left_indices,
        right_indices,
        valid,
        surface_mask,
        active_mask,
        maximum_iterations,
        relaxation,
        compressibility_scale,
        maximum_pressure,
        smoothing_length,
        particle_count,
        accumulation,
        evaluation_dtype,
        accumulation_dtype,
        output_dtype,
    )
    scatter = _prepare_endpoint_scatter(
        left_indices, right_indices, valid, size=particle_count
    )
    _, diagonal = _iisph_diagonal_arrays(
        masses,
        density,
        grad_w,
        wall_grad_sum,
        step_size,
        left_indices,
        right_indices,
        valid,
        compressibility_scale=compressibility_scale,
        particle_count=particle_count,
        accumulation=accumulation,
        evaluation_dtype=evaluation_dtype,
        output_dtype=output_dtype,
        scatter=scatter,
    )
    diag_tol = _diagonal_tolerance(
        step_size, smoothing_length, compressibility_scale, diagonal.dtype
    )
    frozen_active = (
        active_mask & ~surface_mask & (jnp.abs(diagonal) > diag_tol) & (pressure > 0.0)
    )
    if maximum_pressure is not None:
        frozen_active = frozen_active & (
            pressure < jnp.asarray(maximum_pressure, dtype=pressure.dtype)
        )
    residuals = (
        pressure,
        frozen_active,
        diagonal,
        source,
        masses,
        density,
        grad_w,
        wall_grad_sum,
        step_size,
        initial_pressure,
        left_indices,
        right_indices,
        valid,
    )
    return pressure, residuals


def _solve_iisph_pressure_lcp_bwd(
    maximum_iterations: int,
    relaxation: float,
    compressibility_scale: float,
    maximum_pressure: float | None,
    smoothing_length: float,
    particle_count: int,
    accumulation: ParticleAccumulation,
    evaluation_dtype: str,
    accumulation_dtype: str,
    output_dtype: str,
    residuals: tuple[Array, ...],
    cotangent: Array,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    None,
    None,
    None,
    None,
    None,
]:
    del maximum_iterations, relaxation, maximum_pressure, smoothing_length
    (
        pressure,
        frozen_active,
        diagonal,
        source,
        masses,
        density,
        grad_w,
        wall_grad_sum,
        step_size,
        initial_pressure,
        left_indices,
        right_indices,
        valid,
    ) = residuals
    scatter = _prepare_endpoint_scatter(
        left_indices, right_indices, valid, size=particle_count
    )

    def active_matvec(vector: Array) -> Array:
        masked = jnp.where(frozen_active, vector, 0.0)
        image = _iisph_action_arrays(
            masked,
            masses,
            density,
            grad_w,
            wall_grad_sum,
            step_size,
            left_indices,
            right_indices,
            valid,
            compressibility_scale=compressibility_scale,
            particle_count=particle_count,
            accumulation=accumulation,
            evaluation_dtype=evaluation_dtype,
            accumulation_dtype=accumulation_dtype,
            output_dtype=output_dtype,
            scatter=scatter,
        )
        return jnp.where(frozen_active, image, vector)

    def active_rmatvec(vector: Array) -> Array:
        masked = jnp.where(frozen_active, vector, 0.0)
        image = _iisph_transpose_action_arrays(
            masked,
            masses,
            density,
            grad_w,
            wall_grad_sum,
            step_size,
            left_indices,
            right_indices,
            valid,
            compressibility_scale=compressibility_scale,
            particle_count=particle_count,
            accumulation=accumulation,
            evaluation_dtype=evaluation_dtype,
            accumulation_dtype=accumulation_dtype,
            output_dtype=output_dtype,
            scatter=scatter,
        )
        return jnp.where(frozen_active, image, vector)

    space = ArraySpace(pressure.shape, dtype=pressure.dtype)
    adjoint_operator = FunctionLinearOperator(
        active_rmatvec,
        source=space,
        target=space,
        transpose_action=active_matvec,
        closure_convert=False,
    )
    active_diagonal = jnp.where(
        frozen_active,
        diagonal.astype(pressure.dtype),
        jnp.ones_like(pressure),
    )
    preconditioner = DiagonalPreconditioner(
        active_diagonal, space=space, positive_definite=False
    )
    rhs_adjoint = jnp.where(frozen_active, cotangent, 0.0)
    adjoint_result = linalg_solve(
        LinearSystem(adjoint_operator),
        rhs_adjoint,
        policy=LinearSolvePolicy(
            GMRES(restart=min(max(particle_count, 1), 30)),
            preconditioning=PreconditioningPolicy(preconditioner),
            tolerance=TolerancePolicy(
                relative=1e-11,
                absolute=1e-12,
                max_steps=max(2 * particle_count, 100),
            ),
            failure=FailurePolicy("status"),
        ),
    )
    adjoint_value = eqx.error_if(
        jnp.asarray(adjoint_result.value, dtype=pressure.dtype),
        ~adjoint_result.successful,
        "IISPH adjoint Krylov solve failed to converge.",
    )
    multiplier = jnp.where(
        frozen_active, adjoint_value, jnp.asarray(0.0, dtype=pressure.dtype)
    )

    def frozen_residual(
        src: Array,
        m: Array,
        rho: Array,
        gw: Array,
        wg: Array,
        dt: Array,
    ) -> Array:
        ap = _iisph_action_arrays(
            pressure,
            m,
            rho,
            gw,
            wg,
            dt,
            left_indices,
            right_indices,
            valid,
            compressibility_scale=compressibility_scale,
            particle_count=particle_count,
            accumulation=accumulation,
            evaluation_dtype=evaluation_dtype,
            accumulation_dtype=accumulation_dtype,
            output_dtype=output_dtype,
            scatter=scatter,
        )
        return jnp.where(frozen_active, ap - src, 0.0)

    _, vjp_fn = jax.vjp(
        frozen_residual,
        source,
        masses,
        density,
        grad_w,
        wall_grad_sum,
        step_size,
    )
    d_source, d_masses, d_density, d_grad_w, d_wall_grad, d_step_size = vjp_fn(
        -multiplier
    )
    return (
        d_source,
        d_masses,
        d_density,
        d_grad_w,
        d_wall_grad,
        d_step_size,
        jnp.zeros_like(initial_pressure),
        None,
        None,
        None,
        None,
        None,
    )


_solve_iisph_pressure_lcp.defvjp(
    _solve_iisph_pressure_lcp_fwd, _solve_iisph_pressure_lcp_bwd
)


@final
class IISPHStateLayout(StrictModule, NonTrainableState):
    capacity: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    layout_id: str = eqx.field(static=True)

    def __init__(self, capacity: int, dimension: int, /) -> None:
        self.capacity = int(capacity)
        self.dimension = int(dimension)
        self.width = 2 * self.dimension + 1
        self.layout_id = canonical_fingerprint(
            {"kind": "iisph-state-layout", "capacity": capacity, "dimension": dimension}
        )

    def pack(
        self, position: ArrayLike, velocity: ArrayLike, pressure: ArrayLike, /
    ) -> Array:
        q = jnp.asarray(position)
        v = jnp.asarray(velocity)
        p = jnp.asarray(pressure)
        if q.shape != (self.capacity, self.dimension) or v.shape != q.shape:
            raise ValueError("IISPH position/velocity shape mismatch.")
        if p.shape != (self.capacity,):
            raise ValueError("IISPH pressure shape mismatch.")
        return jnp.concatenate((q, v, p[:, None]), axis=-1)

    def unpack(self, state: ArrayLike, /) -> tuple[Array, Array, Array]:
        value = jnp.asarray(state)
        if value.shape != (self.capacity, self.width):
            raise ValueError("IISPH state shape mismatch.")
        return (
            value[:, : self.dimension],
            value[:, self.dimension : 2 * self.dimension],
            value[:, -1],
        )


@final
class IISPHMethodPlan(StrictModule, NonTrainableState):
    reference_density: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    compressibility_modulus: float | None = eqx.field(static=True)
    warm_start_factor: float = eqx.field(static=True)
    maximum_pressure: float | None = eqx.field(static=True)
    qualification: ParticleQualificationProfile
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        reference_density: float,
        /,
        *,
        maximum_iterations: int = 50,
        tolerance: float = 1e-4,
        relaxation: float = 0.5,
        compressibility_modulus: float | None = None,
        warm_start_factor: float = 0.5,
        maximum_pressure: float | None = None,
        qualification: ParticleQualificationProfile | None = None,
    ) -> None:
        if reference_density <= 0.0 or maximum_iterations <= 0 or tolerance <= 0.0:
            raise ValueError("IISPH solve parameters are invalid.")
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("IISPH relaxation must be in (0, 1].")
        if not 0.0 <= warm_start_factor <= 1.0:
            raise ValueError("IISPH warm_start_factor must be in [0, 1].")
        modulus: float | None = None
        if compressibility_modulus is not None:
            modulus = float(compressibility_modulus)
            if not np.isfinite(modulus) or modulus <= 0.0:
                raise ValueError(
                    "IISPH compressibility_modulus must be finite and positive."
                )
        max_pressure: float | None = None
        if maximum_pressure is not None:
            max_pressure = float(maximum_pressure)
            if not np.isfinite(max_pressure) or max_pressure <= 0.0:
                raise ValueError("IISPH maximum_pressure must be finite and positive.")
        self.reference_density = float(reference_density)
        self.maximum_iterations = int(maximum_iterations)
        self.tolerance = float(tolerance)
        self.relaxation = float(relaxation)
        self.compressibility_modulus = modulus
        self.warm_start_factor = float(warm_start_factor)
        self.maximum_pressure = max_pressure
        self.qualification = (
            ParticleQualificationProfile() if qualification is None else qualification
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "iisph-method",
                "reference_density": self.reference_density,
                "maximum_iterations": self.maximum_iterations,
                "tolerance": self.tolerance,
                "relaxation": self.relaxation,
                "compressibility_modulus": self.compressibility_modulus,
                "warm_start_factor": self.warm_start_factor,
                "maximum_pressure": self.maximum_pressure,
                "qualification": self.qualification.profile_id,
            }
        )

    @property
    def compressibility_scale(self) -> float:
        if self.compressibility_modulus is None:
            return 0.0
        return self.reference_density / self.compressibility_modulus


@final
class IISPHStepResult(StrictModule):
    candidate_state: Array
    accepted_state: Array
    pressure: Array
    predicted_density: Array
    corrected_density: Array
    residual: Array
    iterations: Array
    converged: Array
    successful: Array
    free_surface_mask: Array
    constraints: ParticleConstraintResiduals
    numerical_constraints_satisfied: Array
    production_qualified: Array


@final
class PreparedIISPH(StrictModule, NonTrainableState):
    particles: ParticleDiscretization
    neighborhood: AbstractPreparedParticleNeighborhood
    kernel: AbstractSPHSmoothingKernel
    plan: IISPHMethodPlan
    free_surface: FreeSurfaceDetectionPlan | None
    execution: ParticleExecutionPolicy
    precision: ParticlePrecisionPolicy
    layout: IISPHStateLayout
    smoothing_length: float = eqx.field(static=True)
    external_acceleration: Callable[[Array, Array, Array, Any], Array] | None
    prepared_id: str = eqx.field(static=True)

    def __init__(
        self,
        particles: ParticleDiscretization,
        neighborhood: AbstractPreparedParticleNeighborhood,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        plan: IISPHMethodPlan,
        /,
        *,
        free_surface: FreeSurfaceDetectionPlan | None = None,
        external_acceleration: Callable[[Array, Array, Array, Any], Array] | None = None,
        execution: ParticleExecutionPolicy | None = None,
        precision: ParticlePrecisionPolicy | None = None,
    ) -> None:
        self.particles = particles
        self.neighborhood = neighborhood
        self.kernel = kernel
        self.smoothing_length = float(smoothing_length)
        self.plan = plan
        self.free_surface = free_surface
        self.external_acceleration = external_acceleration
        self.execution = (
            ParticleExecutionPolicy(realization=neighborhood.backend)
            if execution is None
            else execution
        )
        self.precision = ParticlePrecisionPolicy() if precision is None else precision
        self.layout = IISPHStateLayout(particles.capacity, particles.ambient_dimension)
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-iisph",
                "particles": particles.prepared_id,
                "neighborhood": neighborhood.prepared_id,
                "kernel": kernel.kernel_id,
                "smoothing_length": smoothing_length,
                "plan": plan.plan_id,
                "free_surface": None if free_surface is None else free_surface.plan_id,
            }
        )

    def initialize_state(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        pressure: ArrayLike | None = None,
        /,
    ) -> Array:
        pos = jnp.asarray(position)
        p = (
            jnp.zeros((self.particles.capacity,), dtype=pos.dtype)
            if pressure is None
            else jnp.asarray(pressure, dtype=pos.dtype)
        )
        return self.layout.pack(pos, velocity, p)

    def _wall_terms(
        self,
        position: Array,
        wall_positions: ArrayLike | None,
        wall_volumes: ArrayLike | None,
        wall_velocities: ArrayLike | None,
    ) -> tuple[Array, Array, Array]:
        if wall_positions is None and wall_volumes is None:
            return (
                jnp.zeros((self.particles.capacity,), dtype=position.dtype),
                jnp.zeros_like(position),
                jnp.zeros((self.particles.capacity,), dtype=position.dtype),
            )
        if wall_positions is None or wall_volumes is None:
            raise ValueError(
                "Both wall_positions and wall_volumes must be supplied together."
            )
        wall_x = jnp.asarray(wall_positions, dtype=position.dtype)
        wall_v_vol = jnp.asarray(wall_volumes, dtype=position.dtype)
        if wall_x.ndim != 2 or wall_x.shape[1] != self.particles.ambient_dimension:
            raise ValueError("wall_positions shape does not match ambient dimension.")
        if wall_v_vol.shape != (wall_x.shape[0],):
            raise ValueError("wall_volumes must match the wall particle count.")
        wall_vel = (
            jnp.zeros_like(wall_x)
            if wall_velocities is None
            else jnp.asarray(wall_velocities, dtype=position.dtype)
        )
        if wall_vel.shape != wall_x.shape:
            raise ValueError("wall_velocities must match wall_positions shape.")
        displacement = position[:, None, :] - wall_x[None, :, :]
        if self.neighborhood.box is not None:
            displacement = self.neighborhood.box.minimum_image(displacement)
        dist_sq = jnp.sum(displacement * displacement, axis=-1)
        zero = jnp.asarray(0.0, dtype=dist_sq.dtype)
        one = jnp.asarray(1.0, dtype=dist_sq.dtype)
        distance = jnp.where(
            dist_sq > zero,
            jnp.sqrt(jnp.where(dist_sq > zero, dist_sq, one)),
            zero,
        )
        support = self.kernel.support_radius(self.smoothing_length)
        wall_valid = self.particles.active_mask[:, None] & (distance < support)
        wall_psi = (
            jnp.asarray(self.plan.reference_density, dtype=position.dtype) * wall_v_vol
        )
        weights = jnp.where(
            wall_valid, self.kernel.value(distance, self.smoothing_length), 0.0
        )
        grad = jnp.where(
            wall_valid[..., None],
            self.kernel.gradient(displacement, distance, self.smoothing_length),
            0.0,
        )
        wall_density = jnp.sum(wall_psi[None, :] * weights, axis=1)
        wall_grad_sum = jnp.sum(wall_psi[None, :, None] * grad, axis=1)
        wall_vel_flux = jnp.sum(
            wall_psi[None, :] * jnp.sum(wall_vel[None, :, :] * grad, axis=-1),
            axis=1,
        )
        return wall_density, wall_grad_sum, wall_vel_flux

    def _precompute_geometry(
        self,
        position: Array,
        *,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
        wall_velocities: ArrayLike | None = None,
    ) -> _IISPHPrecomputedGeometry:
        neighborhood = self.neighborhood.build(position)
        position_ = neighborhood.require_success(position)
        geometry = particle_pair_geometry(
            position_, neighborhood.pair_relation, box=self.neighborhood.box
        )
        valid = geometry.valid & (
            geometry.distance < self.kernel.support_radius(self.smoothing_length)
        )
        grad_w = self.kernel.gradient(
            geometry.displacement, geometry.distance, self.smoothing_length
        )
        fluid_density = sph_summation_density(
            self.particles.safe_masses,
            self.particles.active_mask,
            neighborhood.pair_relation,
            geometry,
            valid,
            self.kernel,
            self.smoothing_length,
            particle_count=self.particles.capacity,
            execution=self.execution,
            precision=self.precision,
        )
        wall_density, wall_grad_sum, wall_velocity_flux = self._wall_terms(
            position_, wall_positions, wall_volumes, wall_velocities
        )
        density = jnp.where(
            self.particles.active_mask,
            fluid_density + wall_density.astype(fluid_density.dtype),
            0.0,
        )
        pairs = neighborhood.pair_relation
        scatter = _prepare_endpoint_scatter(
            pairs.left_indices,
            pairs.right_indices,
            valid,
            size=self.particles.capacity,
        )
        d_ii, diagonal_unit = _iisph_diagonal_arrays(
            self.particles.safe_masses,
            density,
            grad_w,
            wall_grad_sum,
            jnp.asarray(1.0, dtype=position_.dtype),
            pairs.left_indices,
            pairs.right_indices,
            valid,
            compressibility_scale=0.0,
            particle_count=self.particles.capacity,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=scatter,
        )
        return _IISPHPrecomputedGeometry(
            neighborhood,
            geometry,
            grad_w,
            valid,
            density,
            wall_grad_sum,
            wall_velocity_flux,
            d_ii,
            diagonal_unit,
            scatter,
        )

    def pressure_action(
        self,
        position: Array,
        pressure: Array,
        step_size: Array,
        /,
        *,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
    ) -> Array:
        precomputed = self._precompute_geometry(
            jnp.asarray(position),
            wall_positions=wall_positions,
            wall_volumes=wall_volumes,
        )
        pairs = precomputed.neighborhood.pair_relation
        return _iisph_action_arrays(
            jnp.asarray(pressure),
            self.particles.safe_masses,
            precomputed.density,
            precomputed.grad_w,
            precomputed.wall_grad_sum,
            jnp.asarray(step_size),
            pairs.left_indices,
            pairs.right_indices,
            precomputed.valid,
            compressibility_scale=self.plan.compressibility_scale,
            particle_count=self.particles.capacity,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            accumulation_dtype=self.precision.accumulation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=precomputed.scatter,
        )

    def step_detailed(
        self,
        time: Array,
        state: Array,
        step_size: Array,
        args: Any = None,
        /,
        *,
        previous_step_size: ArrayLike | None = None,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
        wall_velocities: ArrayLike | None = None,
    ) -> IISPHStepResult:
        position, velocity, pressure0 = self.layout.unpack(state)
        step_size_ = jnp.asarray(step_size, dtype=position.dtype)
        precomputed = self._precompute_geometry(
            position,
            wall_positions=wall_positions,
            wall_volumes=wall_volumes,
            wall_velocities=wall_velocities,
        )
        pairs = precomputed.neighborhood.pair_relation
        external = (
            jnp.zeros_like(position)
            if self.external_acceleration is None
            else self.external_acceleration(time, position, velocity, args)
        )
        predicted_velocity = velocity + step_size_ * external
        predicted_rate = _density_rate_from_arrays(
            self.particles.safe_masses,
            predicted_velocity,
            pairs.left_indices,
            pairs.right_indices,
            precomputed.grad_w,
            precomputed.valid,
            precomputed.wall_grad_sum,
            precomputed.wall_velocity_flux,
            particle_count=self.particles.capacity,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=precomputed.scatter,
        )
        predicted_density = precomputed.density + step_size_ * predicted_rate
        surface_mask = jnp.zeros((self.particles.capacity,), dtype=jnp.bool_)
        if self.free_surface is not None:
            surface_state = detect_free_surface(
                self.free_surface,
                self.particles,
                precomputed.density,
                pairs,
                precomputed.geometry,
                precomputed.valid,
                self.kernel,
                self.smoothing_length,
                self.execution,
            )
            surface_mask = surface_state.hard_mask
        warm_scale = jnp.asarray(self.plan.warm_start_factor, dtype=position.dtype)
        if previous_step_size is not None:
            prev_dt = jnp.asarray(previous_step_size, dtype=position.dtype)
            ratio = prev_dt / jnp.maximum(step_size_, jnp.finfo(position.dtype).tiny)
            warm_scale = warm_scale * ratio**2
        initial_pressure = jnp.maximum(pressure0 * warm_scale, 0.0)
        if self.plan.maximum_pressure is not None:
            initial_pressure = jnp.minimum(
                initial_pressure,
                jnp.asarray(self.plan.maximum_pressure, dtype=position.dtype),
            )
        source = (
            jnp.asarray(self.plan.reference_density, dtype=predicted_density.dtype)
            - predicted_density
        )
        compressibility_scale = self.plan.compressibility_scale
        pressure = _solve_iisph_pressure_lcp(
            source,
            self.particles.safe_masses,
            precomputed.density,
            precomputed.grad_w,
            precomputed.wall_grad_sum,
            step_size_,
            initial_pressure,
            pairs.left_indices,
            pairs.right_indices,
            precomputed.valid,
            surface_mask,
            self.particles.active_mask,
            self.plan.maximum_iterations,
            self.plan.relaxation,
            compressibility_scale,
            self.plan.maximum_pressure,
            self.smoothing_length,
            self.particles.capacity,
            self.execution.accumulation,
            self.precision.evaluation_dtype,
            self.precision.accumulation_dtype,
            self.precision.output_dtype,
        )
        acceleration = _pressure_acceleration_from_arrays(
            self.particles.safe_masses,
            precomputed.density,
            pressure,
            pairs.left_indices,
            pairs.right_indices,
            precomputed.grad_w,
            precomputed.valid,
            precomputed.wall_grad_sum,
            particle_count=self.particles.capacity,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            accumulation_dtype=self.precision.accumulation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=precomputed.scatter,
        )
        corrected_velocity = predicted_velocity + step_size_ * acceleration
        ap_physical = step_size_**2 * _density_rate_from_arrays(
            self.particles.safe_masses,
            acceleration,
            pairs.left_indices,
            pairs.right_indices,
            precomputed.grad_w,
            precomputed.valid,
            precomputed.wall_grad_sum,
            jnp.zeros((self.particles.capacity,), dtype=acceleration.dtype),
            particle_count=self.particles.capacity,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=precomputed.scatter,
        )
        corrected_density = predicted_density + ap_physical
        target_density = (
            jnp.asarray(self.plan.reference_density, dtype=corrected_density.dtype)
            + jnp.asarray(compressibility_scale, dtype=corrected_density.dtype) * pressure
        )
        diagonal = step_size_**2 * precomputed.diagonal_base - jnp.asarray(
            compressibility_scale, dtype=precomputed.diagonal_base.dtype
        )
        diag_tol = _diagonal_tolerance(
            step_size_, self.smoothing_length, compressibility_scale, diagonal.dtype
        )
        solvable = (
            self.particles.active_mask & ~surface_mask & (jnp.abs(diagonal) > diag_tol)
        )
        rho0 = jnp.asarray(self.plan.reference_density, dtype=corrected_density.dtype)
        zero_res = jnp.asarray(0.0, dtype=corrected_density.dtype)
        density_error = corrected_density - target_density
        lcp_error = jnp.where(
            pressure > jnp.asarray(0.0, dtype=pressure.dtype),
            jnp.abs(density_error),
            jnp.maximum(density_error, zero_res),
        )
        residual = jnp.max(jnp.where(solvable, lcp_error / rho0, zero_res))
        candidate = self.layout.pack(
            position + step_size_ * corrected_velocity, corrected_velocity, pressure
        )
        converged = residual <= self.plan.tolerance
        successful = converged & jnp.all(jnp.isfinite(candidate))
        accepted = jnp.where(successful, candidate, state)
        volumes = self.particles.safe_masses / self.plan.reference_density
        constraints = particle_constraint_residuals(
            corrected_density,
            self.plan.reference_density,
            volumes,
            pressure=pressure,
            atmospheric_pressure=0.0,
            active_mask=self.particles.active_mask,
        )
        constraints_satisfied = self.plan.qualification.constraints_satisfied(constraints)
        production_qualified = successful & constraints_satisfied
        return IISPHStepResult(
            candidate,
            accepted,
            pressure,
            predicted_density,
            corrected_density,
            residual,
            jnp.asarray(self.plan.maximum_iterations, jnp.int32),
            converged,
            successful,
            surface_mask,
            constraints,
            constraints_satisfied,
            production_qualified,
        )


__all__ = [
    "IISPHMethodPlan",
    "IISPHStateLayout",
    "IISPHStepResult",
    "PreparedIISPH",
]
