#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Single-pass GMLS continuum viscoplastic deviatoric stress divergence."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...rheology import GeneralizedNewtonianLaw
from ...typing import parse
from ..particle._moment_regularization import (
    CubicRidgeRegularizationPlan,
    regularize_moment_matrix_cubic,
)
from ._neighbors import _integer, PreparedMeshfreeNeighborhood
from ._operators import MeshfreeOperator
from ._stencils import (
    _compact_root,
    _gmls_weight,
    _safe_norm,
    LocalStencilPolicy,
    LocalStencilRefreshStatus,
    MeshfreeFunctional,
    prepare_local_stencils,
    PreparedLocalStencils,
    refresh_local_stencils,
)


GMLSMomentRegularization: TypeAlias = Literal["none", "cubic-ridge"]


@final
class MomentumDefectLedger(StrictModule):
    """Explicit momentum-conservation defect and conditioning ledger for GMLS stress."""

    net_force: Array
    total_force_magnitude: Array
    relative_momentum_defect: Array
    maximum_condition_estimate: Array
    refused_rows: Array
    finite: Array


@final
class GMLSDeviatoricStressResult(StrictModule):
    """Single-pass GMLS viscoplastic stress divergence, kinematics, and defect ledger."""

    stress_divergence: Array
    force: Array
    velocity_gradient: Array
    divergence: Array
    grad_divergence: Array
    laplacian: Array
    strain_rate: Array
    deviatoric_strain_rate: Array
    shear_rate: Array
    apparent_viscosity: Array
    viscosity_gradient: Array
    ledger: MomentumDefectLedger
    successful: Array


def _unit_multi_index(dimension: int, axis: int, order: int = 1) -> tuple[int, ...]:
    entry = [0] * dimension
    entry[axis] = order
    return tuple(entry)


def _pair_multi_index(dimension: int, first: int, second: int) -> tuple[int, ...]:
    entry = [0] * dimension
    entry[first] += 1
    entry[second] += 1
    return tuple(entry)


def _build_gradient_functionals(dimension: int, /) -> tuple[MeshfreeFunctional, ...]:
    return tuple(
        MeshfreeFunctional(
            (_unit_multi_index(dimension, axis, 1),),
            (1.0,),
            name=f"gmls-d{axis}",
        )
        for axis in range(dimension)
    )


def _build_velocity_functionals(dimension: int, /) -> tuple[MeshfreeFunctional, ...]:
    gradients = _build_gradient_functionals(dimension)
    laplacian = MeshfreeFunctional(
        tuple(_unit_multi_index(dimension, axis, 2) for axis in range(dimension)),
        tuple(1.0 for _ in range(dimension)),
        name="gmls-laplacian",
    )
    hessians = tuple(
        MeshfreeFunctional(
            (_pair_multi_index(dimension, first, second),),
            (1.0,),
            name=f"gmls-d{first}d{second}",
        )
        for first in range(dimension)
        for second in range(first, dimension)
    )
    return gradients + (laplacian,) + hessians


def _default_gmls_policy(
    neighborhood: PreparedMeshfreeNeighborhood,
    /,
) -> LocalStencilPolicy:
    if neighborhood.envelope is None:
        return LocalStencilPolicy(
            approximation="gmls",
            polynomial_degree=2,
            weight_kernel="wendland-c2",
        )
    return LocalStencilPolicy(
        approximation="gmls",
        polynomial_degree=2,
        weight_kernel="wendland-c4",
        support=neighborhood.envelope,
    )


def _linear_stencil_weights(
    offsets: Array,
    valid: Array,
    policy: LocalStencilPolicy,
    /,
) -> tuple[Array, Array, Array]:
    dtype = offsets.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    radius = _safe_norm(offsets)
    if policy.support is None:
        scale = jnp.max(jnp.where(valid, radius, zero), axis=1)
        scale = jnp.where(scale > zero, scale, one)
        weights = jnp.where(
            valid,
            _gmls_weight(radius / scale[:, None], policy.weight_kernel),
            zero,
        )
        return weights, scale, valid
    root, inside = _compact_root(offsets, valid, policy)
    scale = jnp.full((offsets.shape[0],), policy.support.radius, dtype=dtype)
    return root * root, scale, inside


def _cubic_ridge_linear_gradient(
    stencils: PreparedLocalStencils,
    values: Array,
    cubic_plan: CubicRidgeRegularizationPlan,
    /,
) -> tuple[Array, Array, Array]:
    """Compute cubic-ridge-regularized linear GMLS gradient of a nodal scalar field."""
    offsets = stencils.offsets
    dtype = jnp.result_type(offsets.dtype, values.dtype)
    offsets = offsets.astype(dtype)
    field = values.astype(dtype)
    valid = stencils.neighborhood.relation.valid
    source_indices = stencils.neighborhood.relation.source_indices
    weights, scale, active_slots = _linear_stencil_weights(
        offsets, valid, stencils.policy
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    scaled_offsets = offsets / scale[:, None, None]
    neighbor_diff = jnp.where(active_slots, field[source_indices] - field[:, None], zero)
    weighted_offsets = weights[:, :, None] * scaled_offsets
    moment = contract("nka,nkb->nab", weighted_offsets, scaled_offsets)
    rhs = contract("nk,nka->na", neighbor_diff, weighted_offsets)
    regularized = regularize_moment_matrix_cubic(moment, plan=cubic_plan)
    dimension = offsets.shape[-1]
    solve_plan = SmallLinearSolvePlan(dimension, refinement_iterations=1)
    solved = solve_small_linear(solve_plan, regularized.regularized_matrix, rhs)
    gradient = solved.value / scale[:, None]
    successful = regularized.successful & solved.successful
    return gradient, solved.condition_estimate, successful


def _shear_rate_from_deviatoric(
    deviatoric: Array,
    rate_regularization: float,
    /,
) -> Array:
    dtype = deviatoric.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    two_dd = two * jnp.sum(deviatoric * deviatoric, axis=(-2, -1))
    if rate_regularization > 0.0:
        eps = jnp.asarray(rate_regularization, dtype=dtype)
        return jnp.sqrt(two_dd + eps * eps)
    positive = two_dd > zero
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, two_dd, one)), zero)


def _assemble_momentum_defect_ledger(
    force: Array,
    condition_estimates: Array,
    refused_rows: Array,
    /,
) -> MomentumDefectLedger:
    dtype = force.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    net_force = compensated_sum(force, axis=0)
    force_sq = jnp.sum(force * force, axis=-1)
    force_pos = force_sq > zero
    force_norms = jnp.where(
        force_pos, jnp.sqrt(jnp.where(force_pos, force_sq, one)), zero
    )
    total_magnitude = compensated_sum(force_norms)
    net_sq = jnp.sum(net_force * net_force)
    net_norm = jnp.where(
        net_sq > zero, jnp.sqrt(jnp.where(net_sq > zero, net_sq, one)), zero
    )
    relative_defect = jnp.where(
        total_magnitude > zero,
        net_norm / jnp.where(total_magnitude > zero, total_magnitude, one),
        zero,
    )
    finite_cond = jnp.where(
        jnp.isfinite(condition_estimates),
        condition_estimates,
        jnp.asarray(jnp.inf, dtype=dtype),
    )
    max_condition = jnp.max(finite_cond)
    finite = (
        jnp.all(jnp.isfinite(force))
        & jnp.isfinite(net_norm)
        & jnp.isfinite(max_condition)
    )
    return MomentumDefectLedger(
        net_force=net_force,
        total_force_magnitude=total_magnitude,
        relative_momentum_defect=relative_defect,
        maximum_condition_estimate=max_condition,
        refused_rows=refused_rows.astype(jnp.int32),
        finite=finite,
    )


def _build_operators_from_stencils(
    stencils: PreparedLocalStencils,
    viscosity_stencils: PreparedLocalStencils | None,
    dimension: int,
    /,
) -> tuple[
    tuple[MeshfreeOperator, ...],
    MeshfreeOperator,
    tuple[MeshfreeOperator, ...],
    tuple[MeshfreeOperator, ...] | None,
]:
    grad_ops = tuple(MeshfreeOperator(stencils, axis) for axis in range(dimension))
    lap_op = MeshfreeOperator(stencils, dimension)
    hess_count = dimension * (dimension + 1) // 2
    hess_ops = tuple(
        MeshfreeOperator(stencils, dimension + 1 + idx) for idx in range(hess_count)
    )
    visc_grad_ops = (
        None
        if viscosity_stencils is None
        else tuple(
            MeshfreeOperator(viscosity_stencils, axis) for axis in range(dimension)
        )
    )
    return grad_ops, lap_op, hess_ops, visc_grad_ops


def _prepare_viscosity_stencils(
    neighborhood: PreparedMeshfreeNeighborhood,
    positions: ArrayLike,
    active_policy: LocalStencilPolicy,
    reg_mode: GMLSMomentRegularization,
    visc_degree: int,
    quality_target: float,
    dimension: int,
    /,
) -> tuple[CubicRidgeRegularizationPlan | None, PreparedLocalStencils | None]:
    cubic_plan = (
        CubicRidgeRegularizationPlan(quality_target=quality_target)
        if reg_mode == "cubic-ridge"
        else None
    )
    needs_separate = visc_degree != active_policy.polynomial_degree and (
        reg_mode == "none" or visc_degree > 1
    )
    if not needs_separate:
        return cubic_plan, None
    visc_policy = LocalStencilPolicy(
        approximation="gmls",
        polynomial_degree=visc_degree,
        weight_kernel=active_policy.weight_kernel,
        support=active_policy.support,
        coordinate_order=active_policy.coordinate_order,
        condition_limit=active_policy.condition_limit,
        amplification_limit=active_policy.amplification_limit,
        acceptance=active_policy.acceptance,
        chunk_rows=active_policy.chunk_rows,
    )
    visc_stencils = prepare_local_stencils(
        neighborhood,
        positions,
        positions,
        _build_gradient_functionals(dimension),
        visc_policy,
    )
    return cubic_plan, visc_stencils


def _validate_operator_config(
    neighborhood: PreparedMeshfreeNeighborhood,
    law: GeneralizedNewtonianLaw | None,
    policy: LocalStencilPolicy | None,
    viscosity_polynomial_degree: int | None,
    regularization: GMLSMomentRegularization,
    rate_regularization: float,
    /,
) -> tuple[LocalStencilPolicy, GMLSMomentRegularization, int, float]:
    if not isinstance(neighborhood, PreparedMeshfreeNeighborhood):
        raise TypeError("neighborhood must be a PreparedMeshfreeNeighborhood.")
    if neighborhood.relation.source_size != neighborhood.relation.targets_per_case:
        raise ValueError(
            "GMLSDeviatoricStressOperator requires collocated sources and targets."
        )
    if law is not None and not isinstance(law, GeneralizedNewtonianLaw):
        raise TypeError("law must be a GeneralizedNewtonianLaw or None.")
    active_policy = _default_gmls_policy(neighborhood) if policy is None else policy
    if not isinstance(active_policy, LocalStencilPolicy):
        raise TypeError("policy must be a LocalStencilPolicy or None.")
    if active_policy.approximation != "gmls" or active_policy.polynomial_degree < 2:
        raise ValueError(
            "GMLSDeviatoricStressOperator requires GMLS with polynomial_degree >= 2."
        )
    reg_mode = parse(regularization, GMLSMomentRegularization, "regularization")
    visc_degree = (
        active_policy.polynomial_degree
        if viscosity_polynomial_degree is None
        else _integer(viscosity_polynomial_degree, "viscosity_polynomial_degree", 1)
    )
    if visc_degree > active_policy.polynomial_degree:
        raise ValueError(
            "viscosity_polynomial_degree cannot exceed policy.polynomial_degree."
        )
    rate_reg = float(rate_regularization)
    if not isfinite(rate_reg) or rate_reg < 0.0:
        raise ValueError("rate_regularization must be finite and non-negative.")
    return active_policy, reg_mode, visc_degree, rate_reg


@final
class GMLSDeviatoricStressOperator(StrictModule, NonTrainableState):
    """Single-pass GMLS viscoplastic stress divergence operator (Trask et al. 2017; Gross et al. 2020).

    Evaluates:
        div(2 mu D') = mu * [laplacian(v) + (1 - 2/d) grad(div(v))] + 2 D' @ grad(mu)
    from one shared quadratic weighted-SVD GMLS velocity stencil and a linear or
    quadratic GMLS apparent-viscosity gradient, with optional cubic-ridge moment
    regularization and an explicit MomentumDefectLedger.
    """

    stencils: PreparedLocalStencils
    gradient_operators: tuple[MeshfreeOperator, ...]
    laplacian_operator: MeshfreeOperator
    hessian_operators: tuple[MeshfreeOperator, ...]
    viscosity_stencils: PreparedLocalStencils | None
    viscosity_gradient_operators: tuple[MeshfreeOperator, ...] | None
    law: GeneralizedNewtonianLaw | None
    cubic_ridge_plan: CubicRidgeRegularizationPlan | None
    dimension: int = eqx.field(static=True)
    viscosity_polynomial_degree: int = eqx.field(static=True)
    regularization: GMLSMomentRegularization = eqx.field(static=True)
    rate_regularization: float = eqx.field(static=True)
    operator_id: str = eqx.field(static=True)

    def __init__(
        self,
        neighborhood: PreparedMeshfreeNeighborhood,
        positions: ArrayLike,
        /,
        *,
        law: GeneralizedNewtonianLaw | None = None,
        policy: LocalStencilPolicy | None = None,
        viscosity_polynomial_degree: int | None = None,
        regularization: GMLSMomentRegularization = "none",
        quality_target: float = 0.1,
        rate_regularization: float = 0.0,
        operator_id: str | None = None,
    ) -> None:
        active_policy, reg_mode, visc_degree, rate_reg = _validate_operator_config(
            neighborhood,
            law,
            policy,
            viscosity_polynomial_degree,
            regularization,
            rate_regularization,
        )
        dimension = neighborhood.address.dimension
        stencils = prepare_local_stencils(
            neighborhood,
            positions,
            positions,
            _build_velocity_functionals(dimension),
            active_policy,
        )
        cubic_plan, viscosity_stencils = _prepare_viscosity_stencils(
            neighborhood,
            positions,
            active_policy,
            reg_mode,
            visc_degree,
            quality_target,
            dimension,
        )
        grad_ops, lap_op, hess_ops, visc_grad_ops = _build_operators_from_stencils(
            stencils, viscosity_stencils, dimension
        )
        generated = canonical_fingerprint(
            {
                "kind": "gmls-deviatoric-stress-operator",
                "stencils": stencils.prepared_id,
                "viscosity_stencils": None
                if viscosity_stencils is None
                else viscosity_stencils.prepared_id,
                "law": None if law is None else law.law_id,
                "viscosity_polynomial_degree": visc_degree,
                "regularization": reg_mode,
                "cubic_ridge": None if cubic_plan is None else cubic_plan.plan_id,
                "rate_regularization": rate_reg,
            }
        )
        identifier = generated if operator_id is None else str(operator_id)
        if not identifier:
            raise ValueError("operator_id must be non-empty.")

        self.stencils = stencils
        self.gradient_operators = grad_ops
        self.laplacian_operator = lap_op
        self.hessian_operators = hess_ops
        self.viscosity_stencils = viscosity_stencils
        self.viscosity_gradient_operators = visc_grad_ops
        self.law = law
        self.cubic_ridge_plan = cubic_plan
        self.dimension = dimension
        self.viscosity_polynomial_degree = visc_degree
        self.regularization = reg_mode
        self.rate_regularization = rate_reg
        self.operator_id = identifier

    def refresh(
        self, positions: ArrayLike, /
    ) -> tuple[GMLSDeviatoricStressOperator, Array]:
        """Refit stencils at moved node positions within the frozen support envelope."""
        refreshed_vel = refresh_local_stencils(self.stencils, positions, positions)
        accepted_code = jnp.asarray(
            LocalStencilRefreshStatus.ACCEPTED.value, dtype=refreshed_vel.status.dtype
        )
        accepted = refreshed_vel.status == accepted_code
        new_visc_stencils = self.viscosity_stencils
        if self.viscosity_stencils is not None:
            refreshed_visc = refresh_local_stencils(
                self.viscosity_stencils, positions, positions
            )
            accepted = accepted & (refreshed_visc.status == accepted_code)
            new_visc_stencils = refreshed_visc.stencils
        grad_ops, lap_op, hess_ops, visc_grad_ops = _build_operators_from_stencils(
            refreshed_vel.stencils, new_visc_stencils, self.dimension
        )
        updated = eqx.tree_at(
            lambda op: (
                op.stencils,
                op.gradient_operators,
                op.laplacian_operator,
                op.hessian_operators,
                op.viscosity_stencils,
                op.viscosity_gradient_operators,
            ),
            self,
            (
                refreshed_vel.stencils,
                grad_ops,
                lap_op,
                hess_ops,
                new_visc_stencils,
                visc_grad_ops,
            ),
            is_leaf=lambda leaf: leaf is None,
        )
        return updated, accepted

    def _compute_grad_divergence(self, velocity: Array, /) -> Array:
        dimension = self.dimension
        hess_grid: list[list[Array | None]] = [
            [None for _ in range(dimension)] for _ in range(dimension)
        ]
        index = 0
        for first in range(dimension):
            for second in range(first, dimension):
                applied = self.hessian_operators[index].apply(velocity)
                hess_grid[first][second] = applied
                hess_grid[second][first] = applied
                index += 1
        components: list[Array] = []
        for axis in range(dimension):
            total = jnp.zeros((velocity.shape[0],), dtype=velocity.dtype)
            for other in range(dimension):
                entry = hess_grid[axis][other]
                if entry is None:
                    raise RuntimeError("Missing Hessian operator component.")
                total = total + entry[:, other]
            components.append(total)
        return jnp.stack(components, axis=-1)

    def _compute_viscosity_gradient(
        self,
        apparent_viscosity: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        grad_ops = (
            self.gradient_operators
            if self.viscosity_gradient_operators is None
            else self.viscosity_gradient_operators
        )
        svd_grad = jnp.stack([op.apply(apparent_viscosity) for op in grad_ops], axis=-1)
        vel_cond = self.stencils.evidence.condition.astype(apparent_viscosity.dtype)
        vel_ok = self.stencils.evidence.status == 0
        match self.regularization:
            case "none":
                if self.viscosity_stencils is None:
                    return svd_grad, vel_cond, vel_ok
                visc_cond = self.viscosity_stencils.evidence.condition.astype(
                    apparent_viscosity.dtype
                )
                visc_ok = self.viscosity_stencils.evidence.status == 0
                return svd_grad, jnp.maximum(vel_cond, visc_cond), vel_ok & visc_ok
            case "cubic-ridge":
                if self.cubic_ridge_plan is None:
                    raise RuntimeError("Cubic-ridge regularization requires a plan.")
                ridge_grad, ridge_cond, ridge_ok = _cubic_ridge_linear_gradient(
                    self.stencils,
                    apparent_viscosity,
                    self.cubic_ridge_plan,
                )
                if self.viscosity_polynomial_degree == 1:
                    return (
                        ridge_grad,
                        jnp.maximum(
                            vel_cond, ridge_cond.astype(apparent_viscosity.dtype)
                        ),
                        vel_ok & ridge_ok,
                    )
                if self.viscosity_stencils is None:
                    visc_ok = vel_ok
                    visc_cond = vel_cond
                else:
                    visc_ok = self.viscosity_stencils.evidence.status == 0
                    visc_cond = self.viscosity_stencils.evidence.condition.astype(
                        apparent_viscosity.dtype
                    )
                grad_mu = jnp.where(visc_ok[:, None], svd_grad, ridge_grad)
                grad_cond = jnp.where(
                    visc_ok,
                    visc_cond,
                    ridge_cond.astype(apparent_viscosity.dtype),
                )
                cond = jnp.maximum(vel_cond, grad_cond)
                return grad_mu, cond, vel_ok & (visc_ok | ridge_ok)
            case _:
                assert_never(self.regularization)

    def _resolve_apparent_viscosity(
        self,
        shear_rate: Array,
        node_count: int,
        law: GeneralizedNewtonianLaw | None,
        apparent_viscosity: ArrayLike | None,
        /,
    ) -> tuple[Array, Array]:
        dtype = shear_rate.dtype
        if apparent_viscosity is not None and law is not None:
            raise ValueError(
                "Supply either apparent_viscosity or law override, not both."
            )
        if apparent_viscosity is not None:
            mu = jnp.asarray(apparent_viscosity, dtype=dtype)
            if mu.shape == ():
                mu = jnp.full((node_count,), mu, dtype=dtype)
            if mu.shape != (node_count,):
                raise ValueError("apparent_viscosity must be scalar or shape (nodes,).")
            ok = jnp.all(jnp.isfinite(mu) & (mu >= jnp.asarray(0.0, dtype=dtype)))
            return mu, ok
        active_law = self.law if law is None else law
        if active_law is None:
            raise ValueError(
                "GMLSDeviatoricStressOperator.evaluate requires a GeneralizedNewtonianLaw "
                "or explicit apparent_viscosity."
            )
        if not isinstance(active_law, GeneralizedNewtonianLaw):
            raise TypeError("law must be a GeneralizedNewtonianLaw.")
        evaluated = active_law.viscosity(shear_rate)
        return evaluated.viscosity_pa_s.astype(dtype), jnp.all(evaluated.successful)

    def evaluate(
        self,
        velocity: ArrayLike,
        /,
        *,
        law: GeneralizedNewtonianLaw | None = None,
        apparent_viscosity: ArrayLike | None = None,
        volumes: ArrayLike | None = None,
    ) -> GMLSDeviatoricStressResult:
        """Evaluate single-pass div(2 mu D'), kinematics, and MomentumDefectLedger."""
        node_count = self.stencils.neighborhood.relation.source_size
        dimension = self.dimension
        vel = jnp.asarray(velocity)
        if not jnp.issubdtype(vel.dtype, jnp.inexact):
            vel = vel.astype(jnp.float64)
        if vel.shape != (node_count, dimension):
            raise ValueError("velocity must have shape (nodes, dimension).")
        dtype = vel.dtype

        grad_v = jnp.stack(
            [op.apply(vel) for op in self.gradient_operators],
            axis=-1,
        ).astype(dtype)
        divergence = jnp.trace(grad_v, axis1=-2, axis2=-1)
        laplacian = self.laplacian_operator.apply(vel).astype(dtype)
        grad_div = self._compute_grad_divergence(vel).astype(dtype)

        half = jnp.asarray(0.5, dtype=dtype)
        strain_rate = half * (grad_v + jnp.swapaxes(grad_v, -1, -2))
        eye = jnp.eye(dimension, dtype=dtype)[None, :, :]
        inv_dim = jnp.asarray(1.0 / dimension, dtype=dtype)
        deviatoric = strain_rate - (divergence * inv_dim)[:, None, None] * eye
        shear_rate = _shear_rate_from_deviatoric(deviatoric, self.rate_regularization)

        mu, rheology_ok = self._resolve_apparent_viscosity(
            shear_rate, node_count, law, apparent_viscosity
        )
        grad_mu, condition_estimates, stencil_ok = self._compute_viscosity_gradient(mu)
        coeff = jnp.asarray(1.0 - 2.0 / dimension, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        stress_div = mu[:, None] * (laplacian + coeff * grad_div) + two * contract(
            "nab,nb->na", deviatoric, grad_mu
        )
        if volumes is None:
            force = stress_div
        else:
            vol = jnp.asarray(volumes, dtype=dtype)
            if vol.shape != (node_count,):
                raise ValueError("volumes must have shape (nodes,).")
            force = vol[:, None] * stress_div
        refused_rows = jnp.sum(~stencil_ok, dtype=jnp.int32)
        ledger = _assemble_momentum_defect_ledger(
            force, condition_estimates, refused_rows
        )
        successful = ledger.finite & rheology_ok & (refused_rows == 0)
        return GMLSDeviatoricStressResult(
            stress_divergence=stress_div,
            force=force,
            velocity_gradient=grad_v,
            divergence=divergence,
            grad_divergence=grad_div,
            laplacian=laplacian,
            strain_rate=strain_rate,
            deviatoric_strain_rate=deviatoric,
            shear_rate=shear_rate,
            apparent_viscosity=mu,
            viscosity_gradient=grad_mu,
            ledger=ledger,
            successful=successful,
        )


__all__ = [
    "GMLSDeviatoricStressOperator",
    "GMLSDeviatoricStressResult",
    "GMLSMomentRegularization",
    "MomentumDefectLedger",
]
