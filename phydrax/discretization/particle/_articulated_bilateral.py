#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bilateral Schur pre-elimination for closed loops and mimic joint couplings.

For a reduced articulation with bilateral velocity constraints
``J_B v_1 + R λ_B + b_B = 0`` (arising from closed-loop joint closures and
affine mimic couplings) and augmented tree inertia ``H̃ = M(q) + diag(d)``,
eliminating the bilateral multipliers ``λ_B`` yields the exact constrained
inverse-mass operator

    M_c⁻¹ = H̃⁻¹ - Y_B S_reg⁻¹ Y_Bᵀ,    Y_B = H̃⁻¹ J_Bᵀ,    S_reg = J_B Y_B + diag(R).

``ConstrainedArticulatedInverseMassOperator`` maps the articulation's
generalized effort dual space to its generalized velocity space and composes
directly with ``build_delassus_operator`` and ``ContactConeProgram``. Once
external and contact impulses ``τ_ext`` are known,
``recover_bilateral_impulses`` recovers the exact bilateral impulses
``λ_B = -S_reg⁻¹ (b_B + J_B v_free + Y_Bᵀ τ_ext)`` and post-impulse velocity
``v_1 = v_free + H̃⁻¹ τ_ext + Y_B λ_B``, independently certifying
``max(|J_B v_1 + R λ_B + b_B|)`` and ``λ_B · (J_B v_1)``.
"""

from __future__ import annotations

import math
from numbers import Integral
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DenseLinearOperator,
    DualSpace,
    FactorizationPolicy,
    factorize,
    FailurePolicy,
    HermitianSpectrum,
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
    PreparedFactorization,
)
from ._articulated_mass import _require_articulation, PreparedArticulatedMass
from ._articulated_sparse_mass import (
    ConstrainedMassWhitenedRows,
    MassWhitenedRows,
    PreparedSparseArticulatedMass,
    whiten_constraint_rows,
    whitened_schur_update,
)
from ._reduced_articulation import PreparedReducedArticulation
from ._rigid_joint_coordinates import reduced_scalar_joint_coordinate_dofs
from ._rigid_joints import MimicJointCouplingPlan, PreparedRigidJointGraph


type ArticulatedMassFactor = PreparedArticulatedMass | PreparedSparseArticulatedMass


@final
class BilateralSchurPolicy(StrictModule, NonTrainableState):
    """Static regularization, stabilization, row-budget, and rank policy."""

    relative_regularization: float = eqx.field(static=True)
    floor_regularization: float = eqx.field(static=True)
    baumgarte_stiffness: float = eqx.field(static=True)
    max_bilateral_rows: int = eqx.field(static=True)
    condition_limit: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative_regularization: float = 0.0,
        floor_regularization: float = 0.0,
        baumgarte_stiffness: float = 0.0,
        max_bilateral_rows: int = 256,
        condition_limit: float = 1.0e12,
    ) -> None:
        rel = float(relative_regularization)
        floor = float(floor_regularization)
        baumgarte = float(baumgarte_stiffness)
        cond = float(condition_limit)
        if not math.isfinite(rel) or rel < 0.0:
            raise ValueError("relative_regularization must be finite and nonnegative.")
        if not math.isfinite(floor) or floor < 0.0:
            raise ValueError("floor_regularization must be finite and nonnegative.")
        if not math.isfinite(baumgarte) or baumgarte < 0.0:
            raise ValueError("baumgarte_stiffness must be finite and nonnegative.")
        if isinstance(max_bilateral_rows, bool) or not isinstance(
            max_bilateral_rows, int
        ):
            raise TypeError("max_bilateral_rows must be an integer.")
        if max_bilateral_rows < 1:
            raise ValueError("max_bilateral_rows must be at least 1.")
        if not math.isfinite(cond) or cond <= 1.0:
            raise ValueError("condition_limit must be finite and greater than 1.")
        self.relative_regularization = rel
        self.floor_regularization = floor
        self.baumgarte_stiffness = baumgarte
        self.max_bilateral_rows = max_bilateral_rows
        self.condition_limit = cond
        self.policy_id = canonical_fingerprint(
            {
                "kind": "bilateral-schur-policy",
                "relative_regularization": rel.hex(),
                "floor_regularization": floor.hex(),
                "baumgarte_stiffness": baumgarte.hex(),
                "max_bilateral_rows": max_bilateral_rows,
                "condition_limit": cond.hex(),
            }
        )


@final
class BilateralSchurEvidence(StrictModule):
    """Pivot, conditioning, rank, regularization, and residual evidence."""

    minimum_pivot: Array
    condition_estimate: Array
    rank_deficient: Array
    ill_conditioned: Array
    regularization_applied: Array
    constraint_residual: Array
    finite: Array
    successful: Array


@final
class BilateralRecoveryResult(StrictModule):
    """Recovered bilateral impulses, post-impulse velocity, and certification."""

    impulses: Array
    post_velocity: Array
    constraint_residual: Array
    bilateral_work: Array
    finite: Array
    successful: Array


def _solve_schur(factorization: PreparedFactorization | None, rhs: Array, /) -> Array:
    """Solve ``S_reg x = rhs`` through the prepared native ``phydrax.linalg`` Cholesky."""

    if factorization is None or rhs.shape[0] == 0:
        return jnp.zeros_like(rhs)
    return factorization.solve(rhs).value.astype(rhs.dtype)


def _apply_mass_inverse_columns(
    articulation: PreparedReducedArticulation,
    mass: ArticulatedMassFactor,
    configuration: Array,
    columns: Array,
    /,
) -> tuple[Array, Array]:
    """Apply ``H̃⁻¹`` to ``(nv, m)`` effort columns through either mass backend."""

    nv, count = columns.shape
    dtype = columns.dtype
    if isinstance(mass, PreparedSparseArticulatedMass):
        if mass.topology.articulation_id != articulation.prepared_id:
            raise ValueError("Sparse articulated mass does not match articulation.")
        current = mass.is_current(configuration)
        if count == 0:
            return jnp.zeros((nv, 0), dtype=dtype), mass.successful & current
        solved = mass.apply_inverse(columns)
        return solved, mass.successful & current & jnp.all(jnp.isfinite(solved))
    if isinstance(mass, PreparedArticulatedMass):
        if mass.binding.articulation_id != articulation.prepared_id:
            raise ValueError("Prepared articulated mass does not match articulation.")
        diag_check = mass.binding.diagonal_augmentation
        if count == 0:
            current = mass.is_current(
                articulation, configuration, diagonal_augmentation=diag_check
            )
            return jnp.zeros((nv, 0), dtype=dtype), mass.successful & current
        chunk_limit = mass.policy.maximum_rhs
        chunks: list[Array] = []
        ok = jnp.asarray(True, dtype=jnp.bool_)
        for start in range(0, count, chunk_limit):
            stop = min(start + chunk_limit, count)
            res = mass.apply_inverse(
                articulation,
                configuration,
                columns[:, start:stop],
                rhs_axis=1,
                diagonal_augmentation=diag_check,
            )
            chunks.append(res.value)
            ok = ok & res.successful
        return jnp.concatenate(chunks, axis=1), ok
    raise TypeError(
        "mass must be PreparedArticulatedMass or PreparedSparseArticulatedMass."
    )


def _apply_mass_inverse_vector(mass: ArticulatedMassFactor, effort: Array, /) -> Array:
    """Apply ``H̃⁻¹`` to one ``(nv,)`` generalized effort vector."""

    if isinstance(mass, PreparedSparseArticulatedMass):
        return mass.apply_inverse(effort)
    if isinstance(mass, PreparedArticulatedMass):
        return mass.inverse_mass_operator.mv(effort)
    raise TypeError(
        "mass must be PreparedArticulatedMass or PreparedSparseArticulatedMass."
    )


def _validate_loop_graph(
    articulation: PreparedReducedArticulation,
    loop_graph: PreparedRigidJointGraph,
    /,
) -> None:
    if not isinstance(loop_graph, PreparedRigidJointGraph):
        raise TypeError("loop_graph must be PreparedRigidJointGraph or None.")
    if loop_graph.bodies.prepared_id != articulation.graph.bodies.prepared_id:
        raise ValueError(
            "loop_graph must share the articulation's prepared rigid bodies."
        )


def _select_loop_rows(
    articulation: PreparedReducedArticulation,
    loop_graph: PreparedRigidJointGraph,
    /,
) -> np.ndarray:
    """Return packed-residual row indices for active loop closures in ``loop_graph``."""

    _validate_loop_graph(articulation, loop_graph)
    layout = loop_graph.row_layout
    joint_ids = np.asarray(layout.joint_ids, dtype=np.int64)
    row_slots = np.asarray(layout.row_joint_slots, dtype=np.int32)
    graph_id_set = set(joint_ids.tolist())
    tree_id_set = set(np.asarray(articulation.joint_ids, dtype=np.int64).tolist())
    declared_loops = set(articulation.plan.loop_joint_ids)

    if declared_loops and declared_loops.issubset(graph_id_set):
        selected_ids = declared_loops
    elif graph_id_set.isdisjoint(tree_id_set):
        selected_ids = graph_id_set
    else:
        selected_ids = graph_id_set - tree_id_set

    if not selected_ids:
        return np.empty((0,), dtype=np.int32)

    packed_indices = [
        row_idx
        for row_idx in range(row_slots.shape[0])
        if int(joint_ids[int(row_slots[row_idx])]) in selected_ids
    ]
    return np.asarray(packed_indices, dtype=np.int32)


def _validate_explicit_loop_row_indices(
    loop_row_indices: tuple[int, ...],
    packed_row_count: int,
    /,
) -> np.ndarray:
    if isinstance(loop_row_indices, (str, bytes)):
        raise TypeError("loop_row_indices must be a sequence of integer row indices.")
    resolved: list[int] = []
    for raw in loop_row_indices:
        if isinstance(raw, bool) or not isinstance(raw, Integral):
            raise TypeError("loop_row_indices entries must be integers.")
        index = int(raw)
        if index < 0 or index >= packed_row_count:
            raise ValueError(
                f"loop_row_indices entry {index} is out of range [0, {packed_row_count})."
            )
        resolved.append(index)
    return np.asarray(resolved, dtype=np.int32)


def _assemble_loop_constraints(
    articulation: PreparedReducedArticulation,
    loop_graph: PreparedRigidJointGraph | None,
    configuration: Array,
    velocity: Array,
    /,
    *,
    loop_row_indices: tuple[int, ...] | None = None,
) -> tuple[Array, Array, tuple[int, ...]]:
    """Return loop velocity Jacobian ``(m_loop, nv)``, residual ``(m_loop,)``, and rows."""

    dtype = configuration.dtype
    nv = articulation.nv
    if loop_graph is None:
        if loop_row_indices is not None:
            raise ValueError("loop_row_indices requires loop_graph to be provided.")
        return jnp.zeros((0, nv), dtype=dtype), jnp.zeros((0,), dtype=dtype), ()
    _validate_loop_graph(articulation, loop_graph)
    if loop_row_indices is not None:
        selected_host = _validate_explicit_loop_row_indices(
            loop_row_indices, loop_graph.row_layout.row_count
        )
    else:
        selected_host = _select_loop_rows(articulation, loop_graph)
    resolved_rows = tuple(int(item) for item in selected_host.tolist())
    if selected_host.size == 0:
        return (
            jnp.zeros((0, nv), dtype=dtype),
            jnp.zeros((0,), dtype=dtype),
            resolved_rows,
        )
    selected = jnp.asarray(selected_host, dtype=jnp.int32)
    kinematics = articulation.forward_kinematics(configuration, velocity)
    bodies = kinematics.bodies
    c_loop = loop_graph.pack_residuals(loop_graph.residuals(bodies))[selected].astype(
        dtype
    )
    mobile = loop_graph.mobile_indices

    def loop_velocity(tangent: Array) -> Array:
        twists = articulation._body_velocity_from_poses(
            tangent,
            bodies.position,
            bodies.orientation,
            configuration=configuration,
        )
        vel_res = loop_graph.velocity_residuals(
            bodies, twists[mobile, :3], twists[mobile, 3:]
        )
        return loop_graph.pack_residuals(vel_res)[selected].astype(dtype)

    j_loop = jax.jacfwd(loop_velocity)(jnp.zeros((nv,), dtype=dtype))
    return j_loop, c_loop, resolved_rows


def _mimic_dof_indices(
    articulation: PreparedReducedArticulation,
    target_joint_ids: Array,
    label: str,
    /,
) -> tuple[Array, Array, Array]:
    """Resolve scalar-joint ``(q_dofs, v_dofs, valid_mask)`` on host or inside JIT."""

    count = target_joint_ids.shape[0]
    if not isinstance(target_joint_ids, jax_core.Tracer) and not isinstance(
        articulation.joint_ids, jax_core.Tracer
    ):
        q_dofs, v_dofs, _ = reduced_scalar_joint_coordinate_dofs(
            articulation, np.asarray(target_joint_ids), label
        )
        return (
            jnp.asarray(q_dofs, dtype=jnp.int32),
            jnp.asarray(v_dofs, dtype=jnp.int32),
            jnp.ones((count,), dtype=jnp.bool_),
        )
    if articulation.edge_count == 0:
        zeros = jnp.zeros((count,), dtype=jnp.int32)
        return zeros, zeros, jnp.zeros((count,), dtype=jnp.bool_)
    q_starts = jnp.asarray(
        [sl.start for sl in articulation.joint_configuration_slices], dtype=jnp.int32
    )
    v_starts = jnp.asarray(
        [sl.start for sl in articulation.joint_velocity_slices], dtype=jnp.int32
    )
    q_widths = jnp.asarray(articulation.edge_q_widths, dtype=jnp.int32)
    v_widths = jnp.asarray(articulation.edge_v_widths, dtype=jnp.int32)
    matches = articulation.joint_ids[None, :] == target_joint_ids[:, None]
    matched = jnp.any(matches, axis=1)
    edge_idx = jnp.argmax(matches.astype(jnp.int32), axis=1)
    scalar_ok = (q_widths[edge_idx] == 1) & (v_widths[edge_idx] == 1)
    valid = matched & scalar_ok
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    return (
        jnp.where(valid, q_starts[edge_idx], zero_i),
        jnp.where(valid, v_starts[edge_idx], zero_i),
        valid,
    )


def _assemble_mimic_constraints(
    articulation: PreparedReducedArticulation,
    mimics: MimicJointCouplingPlan | None,
    configuration: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Return mimic Jacobian ``(m_mimic, nv)``, residual ``(m_mimic,)``, and validity."""

    dtype = configuration.dtype
    nv = articulation.nv
    true = jnp.asarray(True, dtype=jnp.bool_)
    if mimics is None:
        return jnp.zeros((0, nv), dtype=dtype), jnp.zeros((0,), dtype=dtype), true
    if not isinstance(mimics, MimicJointCouplingPlan):
        raise TypeError("mimics must be MimicJointCouplingPlan or None.")
    count = mimics.count
    if count == 0:
        return jnp.zeros((0, nv), dtype=dtype), jnp.zeros((0,), dtype=dtype), true
    q_f, v_f, valid_f = _mimic_dof_indices(
        articulation, mimics.follower_joint_ids, "Mimic follower"
    )
    q_l, v_l, valid_l = _mimic_dof_indices(
        articulation, mimics.leader_joint_ids, "Mimic leader"
    )
    row_valid = valid_f & valid_l
    mimics_valid = jnp.all(row_valid)
    if articulation.nq == 0 or nv == 0:
        return (
            jnp.zeros((count, nv), dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
            jnp.asarray(False, dtype=jnp.bool_),
        )
    rows = jnp.arange(count, dtype=jnp.int32)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    mult = mimics.multiplier.astype(dtype)
    offset = mimics.offset.astype(dtype)
    j_mimic = (
        jnp.zeros((count, nv), dtype=dtype)
        .at[rows, v_f]
        .set(jnp.where(row_valid, one, zero))
        .at[rows, v_l]
        .add(jnp.where(row_valid, -mult, zero))
    )
    c_raw = configuration[q_f] - (mult * configuration[q_l] + offset)
    c_mimic = jnp.where(row_valid, c_raw, zero)
    return j_mimic, c_mimic, mimics_valid


def _mimic_compliance_terms(
    r_mimic: Array,
    mimics: MimicJointCouplingPlan | None,
    safe_dt: Array,
    dt_valid: Array,
    baumgarte_stiffness: float,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute inertia-invariant mimic compliance ``(cfm, erp, k_p, k_d)``."""

    dtype = r_mimic.dtype
    count = r_mimic.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    baumgarte = jnp.asarray(baumgarte_stiffness, dtype=dtype)
    zeros = jnp.zeros((count,), dtype=dtype)
    default_erp = jnp.full((count,), baumgarte, dtype=dtype)
    if (
        mimics is None
        or count == 0
        or mimics.natural_frequency is None
        or mimics.damping_ratio is None
    ):
        return zeros, default_erp, zeros, zeros
    omega_n = mimics.natural_frequency.astype(dtype)
    zeta = mimics.damping_ratio.astype(dtype)
    compliant = dt_valid & (omega_n > zero) & (r_mimic > zero)
    safe_r = jnp.where(compliant, r_mimic, one)
    k_p = jnp.where(compliant, (omega_n * omega_n) / safe_r, zero)
    k_d = jnp.where(
        compliant, jnp.asarray(2.0, dtype=dtype) * omega_n * zeta / safe_r, zero
    )
    denom_pd = safe_dt * k_p + k_d
    active = compliant & (denom_pd > zero)
    safe_denom = jnp.where(active, denom_pd, one)
    cfm = jnp.where(active, one / (safe_dt * safe_denom), zero)
    erp = jnp.where(active, (safe_dt * k_p) / safe_denom, baumgarte)
    return cfm, erp, k_p, k_d


def _factor_schur_complement(
    schur_sym: Array,
    policy: BilateralSchurPolicy,
    /,
    *,
    row_compliance: Array | None = None,
) -> tuple[
    Array,
    PreparedFactorization | None,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    """Regularize and Cholesky-factor the dual Schur matrix ``S_reg`` fail-closed."""

    m = schur_sym.shape[0]
    dtype = schur_sym.dtype
    if m == 0:
        return (
            jnp.zeros((0,), dtype=dtype),
            None,
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    diag_s = jnp.diagonal(schur_sym)
    reg = jnp.asarray(policy.relative_regularization, dtype=dtype) * jnp.maximum(
        diag_s, zero
    ) + jnp.asarray(policy.floor_regularization, dtype=dtype)
    if row_compliance is not None:
        reg = reg + jnp.maximum(row_compliance.astype(dtype), zero)
    reg_applied = jnp.any(reg > zero)
    s_reg = schur_sym + jnp.diag(reg)

    # Spectral conditioning via native HermitianSpectrum on stop-gradient S_reg
    # detects rank-deficient and ill-conditioned loops without repeated-eigenvalue VJP NaNs.
    spectrum = HermitianSpectrum(jax.lax.stop_gradient(s_reg))
    min_eig = spectrum.minimum_eigenvalue.astype(dtype)
    max_eig = jnp.max(spectrum.eigenvalues).astype(dtype)
    spec_finite = spectrum.valid & jnp.all(jnp.isfinite(s_reg))
    rank_tol = jnp.asarray(64.0 * float(jnp.finfo(dtype).eps), dtype=dtype) * jnp.maximum(
        max_eig, one
    )
    eigs_pos = spec_finite & (min_eig > zero)
    safe_min_eig = jnp.where(eigs_pos, min_eig, one)
    cond_est = jnp.where(
        eigs_pos, max_eig / safe_min_eig, jnp.asarray(jnp.inf, dtype=dtype)
    )
    spec_rank_deficient = ~spec_finite | (min_eig <= rank_tol)
    ill_conditioned = ~spec_rank_deficient & (
        cond_est > jnp.asarray(policy.condition_limit, dtype=dtype)
    )
    cond_ok = spec_finite & ~spec_rank_deficient & ~ill_conditioned

    safe_s = jnp.where(cond_ok, s_reg, jnp.eye(m, dtype=dtype))
    operator = DenseLinearOperator(
        safe_s,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    schur_factor = factorize(
        operator,
        FactorizationPolicy("cholesky", failure=FailurePolicy("status")),
    )
    chol_valid = schur_factor.rank() == m
    rank_deficient = spec_rank_deficient | (cond_ok & ~chol_valid)
    chol_ok = cond_ok & chol_valid
    return (
        reg,
        schur_factor,
        min_eig,
        cond_est,
        rank_deficient,
        ill_conditioned,
        reg_applied,
        chol_ok,
    )


@final
class ConstrainedArticulatedInverseMassOperator(AbstractLinearOperator):
    """Constrained inverse-mass map ``M_c⁻¹ = H̃⁻¹ - Y_B S_reg⁻¹ Y_Bᵀ``."""

    bilateral: PreparedBilateralConstraints

    def __init__(
        self,
        bilateral: PreparedBilateralConstraints,
        /,
        *,
        operator_id: str,
    ) -> None:
        if not isinstance(bilateral, PreparedBilateralConstraints):
            raise TypeError("bilateral must be PreparedBilateralConstraints.")
        self.bilateral = bilateral
        self.source = bilateral.effort_space
        self.target = bilateral.velocity_space
        self.properties = OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        )
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=False
        )
        self.batch_shape = ()
        self.operator_id = str(operator_id)

    def _apply(self, vector: Array, /) -> Array:
        bilateral = self.bilateral
        h_inv_f = _apply_mass_inverse_vector(bilateral.mass, vector)
        if bilateral.row_count == 0 or bilateral.schur_factorization is None:
            return h_inv_f
        rhs = contract("nm,n->m", bilateral.y_matrix, vector)
        solved = jnp.where(
            bilateral.successful,
            _solve_schur(bilateral.schur_factorization, rhs),
            jnp.zeros_like(rhs),
        )
        return h_inv_f - contract("nm,m->n", bilateral.y_matrix, solved)

    def mv(self, vector: ArrayLike, /) -> Array:
        value = self.source.validate(vector)
        return self.target.validate(self._apply(value))

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = self.target.validate(vector)
        return self.source.validate(self._apply(value))

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        covector = jnp.conj(self.target.riesz(vector))
        return self.source.inverse_riesz(jnp.conj(self.transpose_mv(covector)))

    def _materialize(self, /) -> Array:
        raise LinearCapabilityError(
            "Constrained articulated inverse mass does not materialize a dense matrix."
        )


@final
class PreparedBilateralConstraints(StrictModule, NonTrainableState):
    """Configuration-bound bilateral Schur factor for loops and mimic couplings."""

    mass: ArticulatedMassFactor
    jacobian: Array
    position_residual: Array
    bias: Array
    y_matrix: Array
    schur_matrix: Array
    regularization: Array
    schur_factorization: PreparedFactorization | None
    evidence: BilateralSchurEvidence
    policy: BilateralSchurPolicy
    velocity_space: ArraySpace
    effort_space: DualSpace
    bilateral_id: str = eqx.field(static=True)

    @property
    def row_count(self) -> int:
        return self.jacobian.shape[0]

    @property
    def nv(self) -> int:
        return self.jacobian.shape[1]

    @property
    def successful(self) -> Array:
        return self.evidence.successful

    @property
    def constrained_inverse_mass_operator(
        self,
    ) -> ConstrainedArticulatedInverseMassOperator:
        return ConstrainedArticulatedInverseMassOperator(
            self, operator_id=f"{self.bilateral_id}:constrained-inverse-mass"
        )


def prepare_bilateral_constraints(
    articulation: PreparedReducedArticulation,
    mass: ArticulatedMassFactor,
    configuration: ArrayLike,
    velocity: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    loop_graph: PreparedRigidJointGraph | None = None,
    mimics: MimicJointCouplingPlan | None = None,
    policy: BilateralSchurPolicy | None = None,
    loop_row_indices: tuple[int, ...] | None = None,
) -> PreparedBilateralConstraints:
    """Assemble and Schur-factor loop and mimic bilateral constraints at ``(q, v)``."""

    articulation = _require_articulation(articulation)
    policy_ = BilateralSchurPolicy() if policy is None else policy
    if not isinstance(policy_, BilateralSchurPolicy):
        raise TypeError("policy must be BilateralSchurPolicy or None.")
    dtype = articulation.reference_position.dtype
    q = jnp.asarray(configuration, dtype=dtype)
    if q.shape != (articulation.nq,):
        raise ValueError("configuration must have articulation configuration shape.")
    v = jnp.asarray(velocity, dtype=dtype)
    if v.shape != (articulation.nv,):
        raise ValueError("velocity must have articulation velocity shape.")
    dt = jnp.asarray(step_size, dtype=dtype)
    if dt.shape != ():
        raise ValueError("step_size must be scalar.")

    j_loop, c_loop, resolved_loop_rows = _assemble_loop_constraints(
        articulation, loop_graph, q, v, loop_row_indices=loop_row_indices
    )
    j_mimic, c_mimic, mimics_valid = _assemble_mimic_constraints(articulation, mimics, q)
    loop_count = j_loop.shape[0]
    j_b = jnp.concatenate((j_loop, j_mimic), axis=0)
    c_b = jnp.concatenate((c_loop, c_mimic), axis=0)
    row_count = j_b.shape[0]
    if row_count > policy_.max_bilateral_rows:
        raise ValueError(
            f"Bilateral constraint count {row_count} exceeds "
            f"max_bilateral_rows={policy_.max_bilateral_rows}."
        )

    dt_valid = jnp.isfinite(dt) & (dt > jnp.asarray(0.0, dtype=dtype))
    safe_dt = jnp.where(dt_valid, dt, jnp.asarray(1.0, dtype=dtype))
    y_b, mass_ok = _apply_mass_inverse_columns(articulation, mass, q, j_b.T)
    s_raw = contract("mn,nk->mk", j_b, y_b)
    s_sym = 0.5 * (s_raw + s_raw.T)

    r_mimic = jnp.diagonal(s_sym)[loop_count:]
    cfm_mimic, erp_mimic, _, _ = _mimic_compliance_terms(
        r_mimic, mimics, safe_dt, dt_valid, policy_.baumgarte_stiffness
    )
    row_compliance = jnp.concatenate(
        (jnp.zeros((loop_count,), dtype=dtype), cfm_mimic), axis=0
    )
    if policy_.baumgarte_stiffness > 0.0:
        b_loop = (
            jnp.asarray(policy_.baumgarte_stiffness, dtype=dtype) / safe_dt
        ) * c_loop
    else:
        b_loop = jnp.zeros((loop_count,), dtype=dtype)
    b_mimic = (erp_mimic / safe_dt) * c_mimic
    b_b = jnp.concatenate((b_loop, b_mimic), axis=0)

    (
        reg,
        schur_factor,
        min_pivot,
        cond_est,
        rank_deficient,
        ill_conditioned,
        reg_applied,
        chol_ok,
    ) = _factor_schur_complement(s_sym, policy_, row_compliance=row_compliance)

    velocity_residual = (
        jnp.max(
            jnp.abs(contract("mn,n->m", j_b, v) + b_b),
            initial=jnp.asarray(0.0, dtype=dtype),
        )
        if row_count > 0
        else jnp.asarray(0.0, dtype=dtype)
    )
    finite = (
        jnp.all(jnp.isfinite(q))
        & jnp.all(jnp.isfinite(v))
        & jnp.isfinite(dt)
        & jnp.all(jnp.isfinite(j_b))
        & jnp.all(jnp.isfinite(c_b))
        & jnp.all(jnp.isfinite(b_b))
        & jnp.all(jnp.isfinite(y_b))
        & jnp.all(jnp.isfinite(s_sym))
        & jnp.isfinite(velocity_residual)
    )
    successful = (
        finite
        & dt_valid
        & mass_ok
        & mimics_valid
        & chol_ok
        & ~rank_deficient
        & ~ill_conditioned
    )
    evidence = BilateralSchurEvidence(
        min_pivot,
        cond_est,
        rank_deficient,
        ill_conditioned,
        reg_applied,
        velocity_residual,
        finite,
        successful,
    )
    bilateral_id = canonical_fingerprint(
        {
            "kind": "prepared-bilateral-constraints",
            "articulation": articulation.prepared_id,
            "mass": mass.mass_id,
            "loop_graph": None if loop_graph is None else loop_graph.prepared_id,
            "loop_row_indices": list(resolved_loop_rows),
            "mimics": None if mimics is None else mimics.plan_id,
            "policy": policy_.policy_id,
            "row_count": row_count,
        }
    )
    return PreparedBilateralConstraints(
        mass,
        j_b,
        c_b,
        b_b,
        y_b,
        s_sym,
        reg,
        schur_factor,
        evidence,
        policy_,
        articulation.generalized_velocity_space,
        articulation.generalized_effort_space,
        bilateral_id,
    )


def recover_bilateral_impulses(
    prepared_bilateral: PreparedBilateralConstraints,
    free_velocity: ArrayLike,
    external_generalized_impulse: ArrayLike,
    /,
) -> BilateralRecoveryResult:
    """Recover exact bilateral impulses ``λ_B`` and certified post-impulse velocity."""

    if not isinstance(prepared_bilateral, PreparedBilateralConstraints):
        raise TypeError("prepared_bilateral must be PreparedBilateralConstraints.")
    dtype = prepared_bilateral.velocity_space.dtype
    nv = prepared_bilateral.nv
    m = prepared_bilateral.row_count
    v_free = jnp.asarray(free_velocity, dtype=dtype)
    tau_ext = jnp.asarray(external_generalized_impulse, dtype=dtype)
    if v_free.shape != (nv,):
        raise ValueError(f"free_velocity must have shape {(nv,)}; got {v_free.shape}.")
    if tau_ext.shape != (nv,):
        raise ValueError(
            f"external_generalized_impulse must have shape {(nv,)}; got {tau_ext.shape}."
        )
    h_inv_tau = _apply_mass_inverse_vector(prepared_bilateral.mass, tau_ext)
    zero_scalar = jnp.asarray(0.0, dtype=dtype)
    if m == 0:
        cand_vel = v_free + h_inv_tau
        finite = (
            jnp.all(jnp.isfinite(v_free))
            & jnp.all(jnp.isfinite(tau_ext))
            & jnp.all(jnp.isfinite(cand_vel))
        )
        successful = prepared_bilateral.successful & finite
        return BilateralRecoveryResult(
            jnp.zeros((0,), dtype=dtype),
            jnp.where(successful, cand_vel, v_free),
            zero_scalar,
            zero_scalar,
            finite,
            successful,
        )

    j_b = prepared_bilateral.jacobian
    y_b = prepared_bilateral.y_matrix
    b_b = prepared_bilateral.bias
    reg = prepared_bilateral.regularization
    rhs = b_b + contract("mn,n->m", j_b, v_free) + contract("nm,n->m", y_b, tau_ext)
    cand_impulses = -_solve_schur(prepared_bilateral.schur_factorization, rhs)
    cand_vel = v_free + h_inv_tau + contract("nm,m->n", y_b, cand_impulses)
    j_v1 = contract("mn,n->m", j_b, cand_vel)
    residual_vec = j_v1 + reg * cand_impulses + b_b
    constraint_residual = jnp.max(jnp.abs(residual_vec), initial=zero_scalar)
    bilateral_work = jnp.sum(cand_impulses * j_v1)
    finite = (
        jnp.all(jnp.isfinite(v_free))
        & jnp.all(jnp.isfinite(tau_ext))
        & jnp.all(jnp.isfinite(cand_impulses))
        & jnp.all(jnp.isfinite(cand_vel))
        & jnp.isfinite(constraint_residual)
        & jnp.isfinite(bilateral_work)
    )
    successful = prepared_bilateral.successful & finite
    impulses = jnp.where(successful, cand_impulses, jnp.zeros_like(cand_impulses))
    post_velocity = jnp.where(successful, cand_vel, v_free)
    return BilateralRecoveryResult(
        impulses,
        post_velocity,
        constraint_residual,
        jnp.where(successful, bilateral_work, zero_scalar),
        finite,
        successful,
    )


@final
class MimicCouplingBoxRows(StrictModule):
    """Coupled ``ContactBlockIdentity.MIMIC_COUPLING`` rows with physical compliance.

    Emits per-row inertia-invariant compliance ``cfm_i = 1 / (h * (h * k_p + k_d))``,
    bias ``(erp_i / h) * C_i``, sparse DOF indices/weights ``(m, 2)``, and
    effort-derived impulse box bounds ``[h * effort_lower, h * effort_upper]``.
    Rows with at least one finite effort bound receive ``ContactBlockLaw.BOX``;
    unbounded rows receive ``ContactBlockLaw.BILATERAL``.
    """

    dof_indices: Array
    dof_weights: Array
    jacobian: Array
    position_residual: Array
    effective_inverse_mass: Array
    stiffness: Array
    damping: Array
    compliance: Array
    bias: Array
    impulse_lower: Array
    impulse_upper: Array
    block_law: Array
    block_identity: Array
    has_finite_bounds: Array
    valid: Array
    finite: Array
    successful: Array


def prepare_mimic_coupling_rows(
    articulation: PreparedReducedArticulation,
    mass: ArticulatedMassFactor,
    mimics: MimicJointCouplingPlan,
    configuration: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    baumgarte_stiffness: float = 0.0,
) -> MimicCouplingBoxRows:
    """Emit ``ContactBlockIdentity.MIMIC_COUPLING`` rows with compliance and effort bounds."""

    from ...applications.contact._cone import ContactBlockIdentity, ContactBlockLaw

    articulation = _require_articulation(articulation)
    if not isinstance(mimics, MimicJointCouplingPlan):
        raise TypeError("mimics must be MimicJointCouplingPlan.")
    baumgarte = float(baumgarte_stiffness)
    if not math.isfinite(baumgarte) or baumgarte < 0.0:
        raise ValueError("baumgarte_stiffness must be finite and nonnegative.")
    dtype = articulation.reference_position.dtype
    q = jnp.asarray(configuration, dtype=dtype)
    if q.shape != (articulation.nq,):
        raise ValueError("configuration must have articulation configuration shape.")
    dt = jnp.asarray(step_size, dtype=dtype)
    if dt.shape != ():
        raise ValueError("step_size must be scalar.")
    count = mimics.count
    nv = articulation.nv
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    dt_valid = jnp.isfinite(dt) & (dt > zero)
    safe_dt = jnp.where(dt_valid, dt, one)

    if count == 0:
        empty_i = jnp.zeros((0, 2), dtype=jnp.int32)
        empty_w = jnp.zeros((0, 2), dtype=dtype)
        empty_j = jnp.zeros((0, nv), dtype=dtype)
        empty_f = jnp.zeros((0,), dtype=dtype)
        empty_i8 = jnp.zeros((0,), dtype=jnp.int8)
        empty_b = jnp.zeros((0,), dtype=jnp.bool_)
        ok = dt_valid & jnp.all(jnp.isfinite(q))
        return MimicCouplingBoxRows(
            empty_i,
            empty_w,
            empty_j,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_i8,
            empty_i8,
            empty_b,
            empty_b,
            ok,
            ok,
        )

    q_f, v_f, valid_f = _mimic_dof_indices(
        articulation, mimics.follower_joint_ids, "Mimic follower"
    )
    q_l, v_l, valid_l = _mimic_dof_indices(
        articulation, mimics.leader_joint_ids, "Mimic leader"
    )
    row_valid = valid_f & valid_l & (articulation.nq > 0) & (nv > 0)
    mult = mimics.multiplier.astype(dtype)
    offset = mimics.offset.astype(dtype)
    dof_indices = jnp.stack((v_f, v_l), axis=-1)
    dof_weights = jnp.stack(
        (jnp.where(row_valid, one, zero), jnp.where(row_valid, -mult, zero)),
        axis=-1,
    )
    rows_idx = jnp.arange(count, dtype=jnp.int32)
    if nv > 0 and articulation.nq > 0:
        j_mimic = (
            jnp.zeros((count, nv), dtype=dtype)
            .at[rows_idx, v_f]
            .set(dof_weights[:, 0])
            .at[rows_idx, v_l]
            .add(dof_weights[:, 1])
        )
        c_mimic = jnp.where(row_valid, q[q_f] - (mult * q[q_l] + offset), zero)
    else:
        j_mimic = jnp.zeros((count, nv), dtype=dtype)
        c_mimic = jnp.zeros((count,), dtype=dtype)

    if isinstance(mass, PreparedSparseArticulatedMass):
        if mass.topology.articulation_id != articulation.prepared_id:
            raise ValueError("Sparse articulated mass does not match articulation.")
        whitened = whiten_constraint_rows(
            mass,
            dof_indices=dof_indices,
            dof_weights=dof_weights,
            valid=row_valid,
        )
        r_mimic = whitened.diagonal_blocks[:, 0, 0]
        mass_ok = mass.successful & mass.is_current(q) & whitened.finite
    else:
        y_m, mass_ok = _apply_mass_inverse_columns(articulation, mass, q, j_mimic.T)
        r_mimic = jnp.sum(j_mimic * y_m.T, axis=-1)

    cfm, erp, k_p, k_d = _mimic_compliance_terms(
        r_mimic, mimics, safe_dt, dt_valid, baumgarte
    )
    bias = jnp.where(row_valid, (erp / safe_dt) * c_mimic, zero)

    if mimics.effort_lower is None or mimics.effort_upper is None:
        imp_lo = jnp.full((count,), -jnp.inf, dtype=dtype)
        imp_hi = jnp.full((count,), jnp.inf, dtype=dtype)
        has_finite = jnp.zeros((count,), dtype=jnp.bool_)
    else:
        eff_lo = mimics.effort_lower.astype(dtype)
        eff_hi = mimics.effort_upper.astype(dtype)
        imp_lo = jnp.where(
            row_valid, jnp.where(jnp.isfinite(eff_lo), safe_dt * eff_lo, eff_lo), zero
        )
        imp_hi = jnp.where(
            row_valid, jnp.where(jnp.isfinite(eff_hi), safe_dt * eff_hi, eff_hi), zero
        )
        has_finite = row_valid & (jnp.isfinite(eff_lo) | jnp.isfinite(eff_hi))

    block_law = jnp.where(
        has_finite,
        jnp.asarray(int(ContactBlockLaw.BOX), dtype=jnp.int8),
        jnp.asarray(int(ContactBlockLaw.BILATERAL), dtype=jnp.int8),
    )
    block_identity = jnp.full(
        (count,), int(ContactBlockIdentity.MIMIC_COUPLING), dtype=jnp.int8
    )
    finite = (
        jnp.all(jnp.isfinite(q))
        & jnp.isfinite(dt)
        & jnp.all(jnp.isfinite(j_mimic))
        & jnp.all(jnp.isfinite(c_mimic))
        & jnp.all(jnp.isfinite(r_mimic))
        & jnp.all(jnp.isfinite(cfm))
        & jnp.all(jnp.isfinite(bias))
    )
    successful = finite & dt_valid & mass_ok & jnp.all(row_valid)
    return MimicCouplingBoxRows(
        dof_indices,
        dof_weights,
        j_mimic,
        c_mimic,
        r_mimic,
        k_p,
        k_d,
        cfm,
        bias,
        imp_lo,
        imp_hi,
        block_law,
        block_identity,
        has_finite,
        row_valid,
        finite,
        successful,
    )


def whiten_bilateral_schur_rows(
    rows: MassWhitenedRows,
    prepared_bilateral: PreparedBilateralConstraints,
    /,
) -> ConstrainedMassWhitenedRows:
    """Bind Woodbury bilateral Schur coupling to sparse ``MassWhitenedRows``."""

    if not isinstance(prepared_bilateral, PreparedBilateralConstraints):
        raise TypeError("prepared_bilateral must be PreparedBilateralConstraints.")
    if not isinstance(prepared_bilateral.mass, PreparedSparseArticulatedMass):
        raise TypeError(
            "whiten_bilateral_schur_rows requires PreparedSparseArticulatedMass."
        )
    return whitened_schur_update(
        rows,
        prepared_bilateral.mass,
        prepared_bilateral.jacobian,
        prepared_bilateral.schur_factorization,
        bilateral_successful=prepared_bilateral.successful,
    )


__all__ = [
    "BilateralRecoveryResult",
    "BilateralSchurEvidence",
    "BilateralSchurPolicy",
    "ConstrainedArticulatedInverseMassOperator",
    "MimicCouplingBoxRows",
    "PreparedBilateralConstraints",
    "prepare_bilateral_constraints",
    "prepare_mimic_coupling_rows",
    "recover_bilateral_impulses",
    "whiten_bilateral_schur_rows",
]
