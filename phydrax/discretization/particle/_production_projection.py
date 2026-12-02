#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal, overload, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract
from phydrax.typing import PyTree

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DenseLinearOperator,
    DenseLU,
    FailurePolicy,
    GMRES,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSystem,
    OperatorCapabilities,
    OperatorProperties,
    solve,
    TolerancePolicy,
)
from ...sparse import RelationExecutionState
from ...typing import parse
from ._dfsph import DFSPHFactorState, PreparedDFSPH
from ._iisph import (
    _iisph_action_arrays,
    _iisph_transpose_action_arrays,
    PreparedIISPH,
)
from ._pairwise import ParticlePairRelation
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._qualification import ParticleConstraintResiduals


@final
class IISPHAssembledOracle(StrictModule):
    matrix: Array
    action_error: Array
    successful: Array


@final
class IISPHMatrixFreeOperator(AbstractLinearOperator):
    """Matrix-free IISPH/ICSPH pressure operator built from precomputed pair geometry."""

    masses: Array
    density: Array
    pairs: ParticlePairRelation
    grad_w: Array
    valid: Array
    wall_grad_sum: Array
    raw_diagonal: Array
    diagonal: Array
    step_size: Array
    active_mask: Array | None
    scatter: RelationExecutionState | None
    execution: ParticleExecutionPolicy
    precision: ParticlePrecisionPolicy
    compressibility_scale: float = eqx.field(static=True)
    particle_count: int = eqx.field(static=True)
    dynamics_id: str = eqx.field(static=True)
    has_wall: bool = eqx.field(static=True)

    @overload
    def __init__(
        self,
        dynamics: PreparedIISPH,
        position: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
        active_mask: ArrayLike | None = None,
        operator_id: str | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        dynamics: IISPHMatrixFreeOperator,
        /,
        *,
        active_mask: ArrayLike | None = None,
        operator_id: str | None = None,
    ) -> None: ...

    def __init__(
        self,
        dynamics: PreparedIISPH | IISPHMatrixFreeOperator,
        position: ArrayLike | None = None,
        step_size: ArrayLike | None = None,
        /,
        *,
        wall_positions: ArrayLike | None = None,
        wall_volumes: ArrayLike | None = None,
        active_mask: ArrayLike | None = None,
        operator_id: str | None = None,
    ) -> None:
        if isinstance(dynamics, IISPHMatrixFreeOperator):
            if position is not None or step_size is not None:
                raise TypeError(
                    "Re-masking an IISPHMatrixFreeOperator does not accept position or step_size."
                )
            if wall_positions is not None or wall_volumes is not None:
                raise TypeError(
                    "Re-masking an IISPHMatrixFreeOperator does not accept wall geometry."
                )
            count = dynamics.particle_count
            dtype = dynamics.raw_diagonal.dtype
            mask: Array | None = None
            if active_mask is not None:
                mask = jnp.asarray(active_mask, dtype=jnp.bool_)
                if mask.shape != (count,):
                    raise ValueError("active_mask must match the particle capacity.")
                effective_diagonal = jnp.where(
                    mask, dynamics.raw_diagonal, jnp.ones((), dtype=dtype)
                )
            else:
                effective_diagonal = dynamics.raw_diagonal
            self.source = dynamics.source
            self.target = dynamics.target
            self.properties = dynamics.properties
            self.capabilities = dynamics.capabilities
            self.batch_shape = dynamics.batch_shape
            self.masses = dynamics.masses
            self.density = dynamics.density
            self.pairs = dynamics.pairs
            self.grad_w = dynamics.grad_w
            self.valid = dynamics.valid
            self.wall_grad_sum = dynamics.wall_grad_sum
            self.raw_diagonal = dynamics.raw_diagonal
            self.diagonal = effective_diagonal.astype(dtype)
            self.step_size = dynamics.step_size
            self.active_mask = mask
            self.scatter = dynamics.scatter
            self.execution = dynamics.execution
            self.precision = dynamics.precision
            self.compressibility_scale = dynamics.compressibility_scale
            self.particle_count = count
            self.dynamics_id = dynamics.dynamics_id
            self.has_wall = dynamics.has_wall
            self.operator_id = (
                canonical_fingerprint(
                    {
                        "kind": "iisph-matrix-free-operator",
                        "dynamics": dynamics.dynamics_id,
                        "source": dynamics.source.space_id,
                        "has_active_mask": mask is not None,
                        "has_wall": dynamics.has_wall,
                    }
                )
                if operator_id is None
                else str(operator_id)
            )
            return
        if position is None or step_size is None:
            raise TypeError(
                "IISPHMatrixFreeOperator requires dynamics, position, and step_size."
            )
        position_ = jnp.asarray(position)
        step_size_ = jnp.asarray(step_size, dtype=position_.dtype)
        precomputed = dynamics._precompute_geometry(
            position_,
            wall_positions=wall_positions,
            wall_volumes=wall_volumes,
        )
        count = dynamics.particles.capacity
        dtype = jnp.dtype(dynamics.precision.output_dtype)
        space = ArraySpace((count,), dtype=dtype)
        compressibility_scale = dynamics.plan.compressibility_scale
        raw_diagonal = step_size_**2 * precomputed.diagonal_base - jnp.asarray(
            compressibility_scale, dtype=dtype
        )
        mask = None
        if active_mask is not None:
            mask = jnp.asarray(active_mask, dtype=jnp.bool_)
            if mask.shape != (count,):
                raise ValueError("active_mask must match the particle capacity.")
            effective_diagonal = jnp.where(mask, raw_diagonal, jnp.ones((), dtype=dtype))
        else:
            effective_diagonal = raw_diagonal
        has_wall = wall_positions is not None
        self.source = space
        self.target = space
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.masses = dynamics.particles.safe_masses
        self.density = precomputed.density
        self.pairs = precomputed.neighborhood.pair_relation
        self.grad_w = precomputed.grad_w
        self.valid = precomputed.valid
        self.wall_grad_sum = precomputed.wall_grad_sum
        self.raw_diagonal = raw_diagonal.astype(dtype)
        self.diagonal = effective_diagonal.astype(dtype)
        self.step_size = step_size_.astype(dtype)
        self.active_mask = mask
        self.scatter = precomputed.scatter
        self.execution = dynamics.execution
        self.precision = dynamics.precision
        self.compressibility_scale = compressibility_scale
        self.particle_count = count
        self.dynamics_id = dynamics.prepared_id
        self.has_wall = has_wall
        self.operator_id = (
            canonical_fingerprint(
                {
                    "kind": "iisph-matrix-free-operator",
                    "dynamics": dynamics.prepared_id,
                    "source": space.space_id,
                    "has_active_mask": mask is not None,
                    "has_wall": has_wall,
                }
            )
            if operator_id is None
            else str(operator_id)
        )

    def _apply(self, vector: Array) -> Array:
        if self.active_mask is not None:
            masked = jnp.where(self.active_mask, vector, 0.0)
            image = _iisph_action_arrays(
                masked,
                self.masses,
                self.density,
                self.grad_w,
                self.wall_grad_sum,
                self.step_size,
                self.pairs.left_indices,
                self.pairs.right_indices,
                self.valid,
                compressibility_scale=self.compressibility_scale,
                particle_count=self.particle_count,
                accumulation=self.execution.accumulation,
                evaluation_dtype=self.precision.evaluation_dtype,
                accumulation_dtype=self.precision.accumulation_dtype,
                output_dtype=self.precision.output_dtype,
                scatter=self.scatter,
            )
            return jnp.where(self.active_mask, image, vector)
        return _iisph_action_arrays(
            vector,
            self.masses,
            self.density,
            self.grad_w,
            self.wall_grad_sum,
            self.step_size,
            self.pairs.left_indices,
            self.pairs.right_indices,
            self.valid,
            compressibility_scale=self.compressibility_scale,
            particle_count=self.particle_count,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            accumulation_dtype=self.precision.accumulation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=self.scatter,
        )

    def with_active_mask(self, active_mask: ArrayLike, /) -> IISPHMatrixFreeOperator:
        return IISPHMatrixFreeOperator(self, active_mask=active_mask)

    def mv(self, vector: PyTree[Any], /) -> Array:
        validated = jnp.asarray(self.source.validate(vector))
        return self._apply(validated)

    def _apply_transpose(self, vector: Array) -> Array:
        if self.active_mask is not None:
            masked = jnp.where(self.active_mask, vector, 0.0)
            image = _iisph_transpose_action_arrays(
                masked,
                self.masses,
                self.density,
                self.grad_w,
                self.wall_grad_sum,
                self.step_size,
                self.pairs.left_indices,
                self.pairs.right_indices,
                self.valid,
                compressibility_scale=self.compressibility_scale,
                particle_count=self.particle_count,
                accumulation=self.execution.accumulation,
                evaluation_dtype=self.precision.evaluation_dtype,
                accumulation_dtype=self.precision.accumulation_dtype,
                output_dtype=self.precision.output_dtype,
                scatter=self.scatter,
            )
            return jnp.where(self.active_mask, image, vector)
        return _iisph_transpose_action_arrays(
            vector,
            self.masses,
            self.density,
            self.grad_w,
            self.wall_grad_sum,
            self.step_size,
            self.pairs.left_indices,
            self.pairs.right_indices,
            self.valid,
            compressibility_scale=self.compressibility_scale,
            particle_count=self.particle_count,
            accumulation=self.execution.accumulation,
            evaluation_dtype=self.precision.evaluation_dtype,
            accumulation_dtype=self.precision.accumulation_dtype,
            output_dtype=self.precision.output_dtype,
            scatter=self.scatter,
        )

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        validated = jnp.asarray(self.target.validate(vector))
        return self._apply_transpose(validated)

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        return self.transpose_mv(vector)

    def _assemble_diagonal(self, /) -> Array:
        return self.diagonal

    def _materialize(self, /) -> Array:
        basis = jnp.eye(self.particle_count, dtype=self.diagonal.dtype)
        return jax.vmap(self._apply)(basis).T


def solve_iisph_krylov(
    operator: IISPHMatrixFreeOperator,
    right_hand_side: ArrayLike,
    /,
    *,
    policy: LinearSolvePolicy | None = None,
    initial_guess: ArrayLike | None = None,
) -> LinearSolveResult:
    """Solve one matrix-free IISPH linear system with phydrax.linalg Krylov."""
    dtype = operator.diagonal.dtype
    rhs = jnp.asarray(right_hand_side, dtype=dtype)
    solve_policy = (
        LinearSolvePolicy(
            GMRES(restart=min(max(operator.particle_count, 1), 30)),
            tolerance=TolerancePolicy(relative=1e-11, absolute=1e-12),
            failure=FailurePolicy("status"),
        )
        if policy is None
        else policy
    )
    guess = None if initial_guess is None else jnp.asarray(initial_guess, dtype=dtype)
    return solve(
        LinearSystem(operator),
        rhs,
        policy=solve_policy,
        initial_guess=guess,
    )


def assemble_iisph_operator(
    dynamics: PreparedIISPH,
    position: ArrayLike,
    step_size: ArrayLike,
    /,
) -> IISPHAssembledOracle:
    position_ = jnp.asarray(position)
    operator = IISPHMatrixFreeOperator(dynamics, position_, step_size)
    count = dynamics.particles.capacity
    matrix = operator._materialize()
    probe = jnp.linspace(0.1, 1.0, count, dtype=position_.dtype)
    direct = operator.mv(probe)
    assembled = matrix @ probe
    error = jnp.max(jnp.abs(direct - assembled))
    return IISPHAssembledOracle(matrix, error, jnp.isfinite(error))


@final
class IISPHOperatorDiagnostics(StrictModule):
    symmetry_defect: Array
    diagonal_minimum: Array
    row_sum_defect: Array
    minimum_quadratic_form: Array
    finite: Array


def diagnose_iisph_operator(oracle: IISPHAssembledOracle, /) -> IISPHOperatorDiagnostics:
    matrix = oracle.matrix
    scale = jnp.maximum(jnp.max(jnp.abs(matrix)), jnp.finfo(matrix.dtype).tiny)
    symmetry = jnp.max(jnp.abs(matrix - matrix.T)) / scale
    diagonal = jnp.min(jnp.diag(matrix))
    row_sum = jnp.max(jnp.abs(jnp.sum(matrix, axis=1))) / scale
    probes = jnp.stack(
        (
            jnp.ones((matrix.shape[0],), matrix.dtype),
            jnp.linspace(-1.0, 1.0, matrix.shape[0], dtype=matrix.dtype),
        )
    )
    quadratic = jax.vmap(lambda value: value @ matrix @ value)(probes)
    return IISPHOperatorDiagnostics(
        symmetry,
        diagonal,
        row_sum,
        jnp.min(quadratic),
        jnp.all(jnp.isfinite(matrix)),
    )


def pressure_complementarity_residual(
    pressure: ArrayLike,
    constraint: ArrayLike,
    /,
    *,
    atmospheric_pressure: ArrayLike = 0.0,
    active_mask: ArrayLike | None = None,
) -> Array:
    pressure_ = jnp.asarray(pressure)
    constraint_ = jnp.asarray(constraint)
    gap = pressure_ - jnp.asarray(atmospheric_pressure, pressure_.dtype)
    mask = (
        jnp.ones(gap.shape, dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    residual = (
        jnp.maximum(-gap, 0.0)
        + jnp.maximum(constraint_, 0.0)
        + jnp.abs(gap * constraint_)
    )
    return jnp.max(jnp.where(mask, residual, 0.0))


def rescale_pressure_warm_start(
    pressure: ArrayLike, old_step_size: ArrayLike, new_step_size: ArrayLike, /
) -> Array:
    old = jnp.asarray(old_step_size)
    new = jnp.asarray(new_step_size)
    return jnp.asarray(pressure) * (old / new) ** 2


@final
class FrozenActiveProjectionDerivative(StrictModule):
    tangent: Array
    residual: Array
    successful: Array


def iisph_frozen_active_tangent(
    oracle: IISPHAssembledOracle | IISPHMatrixFreeOperator,
    right_hand_side_derivative: ArrayLike,
    active_mask: ArrayLike,
    /,
    *,
    policy: LinearSolvePolicy | None = None,
) -> FrozenActiveProjectionDerivative:
    active = jnp.asarray(active_mask, dtype=jnp.bool_)
    if isinstance(oracle, IISPHMatrixFreeOperator):
        constrained_op = oracle.with_active_mask(active)
        rhs = jnp.where(
            active,
            -jnp.asarray(right_hand_side_derivative, dtype=constrained_op.diagonal.dtype),
            0.0,
        )
        result = solve_iisph_krylov(constrained_op, rhs, policy=policy)
        residual = constrained_op.mv(result.value) - rhs
        return FrozenActiveProjectionDerivative(
            result.value,
            jnp.max(jnp.abs(residual)),
            result.successful,
        )
    matrix = oracle.matrix
    constrained = jnp.where(active[:, None] & active[None, :], matrix, 0.0)
    constrained = constrained + jnp.diag((~active).astype(matrix.dtype))
    rhs = jnp.where(
        active,
        -jnp.asarray(right_hand_side_derivative, dtype=matrix.dtype),
        0.0,
    )
    solve_policy = LinearSolvePolicy(DenseLU()) if policy is None else policy
    result = solve(
        LinearSystem(DenseLinearOperator(constrained)),
        rhs,
        policy=solve_policy,
    )
    residual = constrained @ result.value - rhs
    return FrozenActiveProjectionDerivative(
        result.value,
        jnp.max(jnp.abs(residual)),
        result.successful,
    )


@final
class DFSPHFactorOracle(StrictModule):
    factor: DFSPHFactorState
    finite: Array
    minimum_denominator: Array


def dfsph_factor_oracle(
    dynamics: PreparedDFSPH, position: ArrayLike, /
) -> DFSPHFactorOracle:
    factor = dynamics.factor(jnp.asarray(position))
    return DFSPHFactorOracle(
        factor,
        jnp.all(jnp.isfinite(factor.alpha) & jnp.isfinite(factor.denominator)),
        jnp.min(factor.denominator),
    )


def dfsph_constraints_satisfied(
    constraints: ParticleConstraintResiduals,
    /,
    *,
    density_tolerance: float = 1e-3,
    divergence_tolerance: float = 1e-3,
) -> Array:
    return (
        (constraints.relative_density_linf <= density_tolerance)
        & (constraints.relative_density_l2 <= density_tolerance)
        & (constraints.relative_divergence_linf <= divergence_tolerance)
        & (constraints.relative_divergence_l2 <= divergence_tolerance)
    )


def rescale_dfsph_warm_start(
    density_multiplier: ArrayLike,
    divergence_multiplier: ArrayLike,
    old_step_size: ArrayLike,
    new_step_size: ArrayLike,
    /,
) -> tuple[Array, Array]:
    ratio = jnp.asarray(old_step_size) / jnp.asarray(new_step_size)
    return (
        jnp.asarray(density_multiplier) * ratio**2,
        jnp.asarray(divergence_multiplier) * ratio,
    )


ProjectionAccelerationKind: TypeAlias = Literal["reference", "chebyshev", "anderson"]


@final
class ProjectedIterationAccelerationPlan(StrictModule, NonTrainableState):
    kind: ProjectionAccelerationKind = eqx.field(static=True)
    relaxation_minimum: float = eqx.field(static=True)
    relaxation_maximum: float = eqx.field(static=True)
    window_size: int = eqx.field(static=True)
    anderson_damping: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: ProjectionAccelerationKind = "reference",
        /,
        *,
        relaxation_minimum: float = 0.3,
        relaxation_maximum: float = 0.9,
        window_size: int = 4,
        anderson_damping: float = 1e-10,
    ) -> None:
        kind = parse(kind, ProjectionAccelerationKind, "kind")
        if not 0.0 < relaxation_minimum <= relaxation_maximum <= 1.0:
            raise ValueError("Projection relaxation bounds are invalid.")
        window = int(window_size)
        if window < 1:
            raise ValueError("Anderson window_size must be positive.")
        damping = float(anderson_damping)
        if not np.isfinite(damping) or damping < 0.0:
            raise ValueError("anderson_damping must be finite and non-negative.")
        self.kind = kind
        self.relaxation_minimum = float(relaxation_minimum)
        self.relaxation_maximum = float(relaxation_maximum)
        self.window_size = window
        self.anderson_damping = damping
        self.plan_id = canonical_fingerprint(
            {
                "kind": "projected-iteration-acceleration",
                "method": kind,
                "relaxation_minimum": self.relaxation_minimum,
                "relaxation_maximum": self.relaxation_maximum,
                "window_size": self.window_size,
                "anderson_damping": self.anderson_damping,
            }
        )

    def relaxation(
        self, iteration: ArrayLike, maximum_iterations: int, /
    ) -> Array | float:
        fraction = jnp.asarray(iteration) / jnp.maximum(maximum_iterations - 1, 1)
        match self.kind:
            case "reference":
                return jnp.asarray(self.relaxation_minimum)
            case "chebyshev":
                phase = jnp.pi * (fraction + 0.5 / maximum_iterations)
                return self.relaxation_minimum + (
                    self.relaxation_maximum - self.relaxation_minimum
                ) * 0.5 * (1.0 - jnp.cos(phase))
            case "anderson":
                return jnp.asarray(self.relaxation_maximum)
            case _:
                assert_never(self.kind)


@final
class ProductionProjectedSolvePlan(StrictModule, NonTrainableState):
    maximum_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    acceleration: ProjectedIterationAccelerationPlan
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        maximum_iterations: int = 100,
        tolerance: float = 1e-8,
        acceleration: ProjectedIterationAccelerationPlan | None = None,
    ) -> None:
        if maximum_iterations <= 0 or tolerance <= 0.0:
            raise ValueError("Projected solve controls are invalid.")
        self.maximum_iterations = int(maximum_iterations)
        self.tolerance = float(tolerance)
        self.acceleration = (
            ProjectedIterationAccelerationPlan() if acceleration is None else acceleration
        )
        self.plan_id = canonical_fingerprint(
            {
                "kind": "production-projected-solve",
                "maximum_iterations": maximum_iterations,
                "tolerance": tolerance,
                "acceleration": self.acceleration.plan_id,
            }
        )


@final
class ProductionProjectedSolveResult(StrictModule):
    value: Array
    residual: Array
    complementarity: Array
    iterations: Array
    converged: Array
    successful: Array


def _lcp_min_residual(
    pressure: Array,
    constraint: Array,
    diag_sign: Array,
    atmospheric_pressure: Array,
    /,
) -> Array:
    gap = pressure - atmospheric_pressure
    signed_dual = diag_sign * constraint
    return jnp.max(jnp.abs(jnp.minimum(gap, signed_dual)))


def _run_projected_anderson(
    plan: ProductionProjectedSolvePlan,
    matvec: Callable[[Array], Array],
    rhs: Array,
    safe_diagonal: Array,
    diag_sign: Array,
    initial_pressure: Array,
    atmospheric: Array,
    /,
) -> Array:
    window = plan.acceleration.window_size
    omega = jnp.asarray(plan.acceleration.relaxation_maximum, dtype=rhs.dtype)
    damping = jnp.asarray(plan.acceleration.anderson_damping, dtype=rhs.dtype)
    tiny = jnp.finfo(rhs.dtype).tiny
    slot_indices = jnp.arange(window, dtype=jnp.int32)
    solve_policy = LinearSolvePolicy(
        DenseLU(),
        failure=FailurePolicy("status"),
    )

    def fixed_point_step(pressure: Array) -> Array:
        residual = matvec(pressure) - rhs
        return jnp.maximum(pressure - omega * residual / safe_diagonal, atmospheric)

    def body(
        iteration: Array, carry: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array]:
        pressure, g_hist, f_hist, count = carry
        g_k = fixed_point_step(pressure)
        f_k = g_k - pressure
        slot_valid = slot_indices < count
        df = jnp.where(slot_valid[:, None], f_hist - f_k[None, :], 0.0)
        dg = jnp.where(slot_valid[:, None], g_hist - g_k[None, :], 0.0)
        gram = contract("in,jn->ij", df, df)
        rhs_ls = -contract("in,n->i", df, f_k)
        active_pair = slot_valid[:, None] & slot_valid[None, :]
        trace_scale = jnp.maximum(
            jnp.trace(gram) / jnp.asarray(window, dtype=rhs.dtype),
            jnp.asarray(1e-30, dtype=rhs.dtype),
        )
        reg = jnp.maximum(damping * trace_scale, tiny)
        system_matrix = jnp.where(active_pair, gram, 0.0) + jnp.diag(
            jnp.where(slot_valid, reg, jnp.ones((), dtype=rhs.dtype))
        )
        system_rhs = jnp.where(slot_valid, rhs_ls, 0.0)
        ls_result = solve(
            LinearSystem(DenseLinearOperator(system_matrix)),
            system_rhs,
            policy=solve_policy,
        )
        weights = jnp.where(slot_valid & ls_result.successful, ls_result.value, 0.0)
        candidate = jnp.maximum(g_k + contract("i,in->n", weights, dg), atmospheric)
        base_res = _lcp_min_residual(g_k, matvec(g_k) - rhs, diag_sign, atmospheric)
        cand_res = _lcp_min_residual(
            candidate, matvec(candidate) - rhs, diag_sign, atmospheric
        )
        accept = (
            (count > 0)
            & jnp.all(jnp.isfinite(candidate))
            & (cand_res <= 10.0 * base_res + jnp.asarray(1e-12, dtype=rhs.dtype))
        )
        next_pressure = jnp.where(accept, candidate, g_k)
        slot = iteration % window
        next_g_hist = g_hist.at[slot].set(g_k)
        next_f_hist = f_hist.at[slot].set(f_k)
        next_count = jnp.minimum(count + 1, window)
        return next_pressure, next_g_hist, next_f_hist, next_count

    empty = jnp.zeros((window,) + initial_pressure.shape, dtype=initial_pressure.dtype)
    pressure_final, _, _, _ = jax.lax.fori_loop(
        0,
        plan.maximum_iterations,
        body,
        (initial_pressure, empty, empty, jnp.asarray(0, dtype=jnp.int32)),
    )
    return pressure_final


def solve_projected_pressure(
    plan: ProductionProjectedSolvePlan,
    oracle: IISPHAssembledOracle | IISPHMatrixFreeOperator,
    right_hand_side: ArrayLike,
    initial_pressure: ArrayLike,
    /,
    *,
    atmospheric_pressure: float = 0.0,
) -> ProductionProjectedSolveResult:
    if isinstance(oracle, IISPHMatrixFreeOperator):
        dtype = oracle.diagonal.dtype
        diagonal = oracle.diagonal
        matvec: Callable[[Array], Array] = oracle.mv
    else:
        matrix = oracle.matrix
        dtype = matrix.dtype
        diagonal = jnp.diag(matrix)

        def dense_matvec(value: Array) -> Array:
            return matrix @ value

        matvec = dense_matvec
    rhs = jnp.asarray(right_hand_side, dtype=dtype)
    p0 = jnp.asarray(initial_pressure, dtype=dtype)
    atmospheric = jnp.asarray(atmospheric_pressure, dtype=dtype)
    diag_sign = jnp.where(
        diagonal < 0.0,
        jnp.asarray(-1.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )
    max_abs_diag = jnp.max(jnp.abs(diagonal))
    diag_tol = jnp.maximum(
        jnp.asarray(100.0, dtype=dtype) * jnp.finfo(dtype).eps * max_abs_diag,
        jnp.finfo(dtype).tiny,
    )
    safe_diagonal = jnp.where(jnp.abs(diagonal) > diag_tol, diagonal, diag_sign)

    match plan.acceleration.kind:
        case "anderson":
            pressure = _run_projected_anderson(
                plan, matvec, rhs, safe_diagonal, diag_sign, p0, atmospheric
            )
        case "reference" | "chebyshev":

            def body(iteration: Array, current: Array) -> Array:
                residual = matvec(current) - rhs
                relaxation = plan.acceleration.relaxation(
                    iteration, plan.maximum_iterations
                )
                return jnp.maximum(
                    current - relaxation * residual / safe_diagonal,
                    atmospheric,
                )

            pressure = jax.lax.fori_loop(0, plan.maximum_iterations, body, p0)
        case _:
            assert_never(plan.acceleration.kind)

    constraint = matvec(pressure) - rhs
    signed_dual = diag_sign * constraint
    lcp_residual = _lcp_min_residual(pressure, constraint, diag_sign, atmospheric)
    # Pass -signed_dual so pressure_complementarity_residual enforces signed_dual >= 0
    # consistently for both SPD (A p - b >= 0) and NSD IISPH (A p - b <= 0) operators.
    complementarity = pressure_complementarity_residual(
        pressure, -signed_dual, atmospheric_pressure=atmospheric_pressure
    )
    converged = (lcp_residual <= plan.tolerance) & (complementarity <= plan.tolerance)
    return ProductionProjectedSolveResult(
        pressure,
        lcp_residual,
        complementarity,
        jnp.asarray(plan.maximum_iterations, jnp.int32),
        converged,
        converged & jnp.all(jnp.isfinite(pressure)),
    )


__all__ = [
    "DFSPHFactorOracle",
    "FrozenActiveProjectionDerivative",
    "IISPHAssembledOracle",
    "IISPHMatrixFreeOperator",
    "IISPHOperatorDiagnostics",
    "ProductionProjectedSolvePlan",
    "ProductionProjectedSolveResult",
    "ProjectedIterationAccelerationPlan",
    "ProjectionAccelerationKind",
    "assemble_iisph_operator",
    "dfsph_constraints_satisfied",
    "dfsph_factor_oracle",
    "diagnose_iisph_operator",
    "iisph_frozen_active_tangent",
    "pressure_complementarity_residual",
    "rescale_dfsph_warm_start",
    "rescale_pressure_warm_start",
    "solve_iisph_krylov",
    "solve_projected_pressure",
]
