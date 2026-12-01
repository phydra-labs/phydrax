#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Articulated fixed and spatial tendons with exact coupled mass and wrapping.

Provides:

* :class:`FixedTendonPlan` / :class:`PreparedFixedTendon`: affine joint-space
  tendons ``u_k(q) = offset_k + sum_j c_{k,j} q_j`` with rest length, bilateral
  spring-damper rows, unilateral lower/upper limits with active limit velocity
  damping, and exact coupled effective inverse mass ``r_k = J_k M̃⁻¹ J_kᵀ``
  computed via :class:`~phydrax.discretization.particle._articulated_sparse_mass.MassWhitenedRows`
  (never a ``1/N`` approximation).
* :class:`TendonWrapPlan`, :class:`SpatialTendonPlan`, and
  :class:`PreparedSpatialTendon`: binds
  :class:`~phydrax.applications.robotics.FixedBodyRoutePlan` plus optional
  body-attached sphere and 3D helical cylinder wrap obstacles to
  :class:`PreparedReducedArticulation`, producing exact manifold length
  Jacobians ``J_L(q) in R^{T x nv}`` (valid for ``nq != nv``) and exact
  ``-J_Lᵀ T`` pulley forces on all intermediate links and wrap-bearing bodies.
* :class:`TendonConstraintRows`: canonical spring and unilateral limit rows
  ready for coupled PGS, TGS, and certified solvers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import assert_never, final, Literal, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._admissibility import domain_guard, safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import ArraySpace, FunctionLinearOperator
from ...typing import checked, parse
from ._articulated_kinematics import articulated_body_velocity_transpose
from ._articulated_mass import PreparedArticulatedMass
from ._articulated_sparse_mass import (
    MassWhitenedRows,
    PreparedSparseArticulatedMass,
    whiten_constraint_rows,
)
from ._reduced_articulation import PreparedReducedArticulation
from ._rigid_body import (
    _quaternion_conjugate,
    _quaternion_multiply,
    quaternion_rotation_matrix,
)
from ._rigid_joint_coordinates import reduced_scalar_joint_coordinate_dofs


if TYPE_CHECKING:
    from ...applications.robotics._fixed_body_route import FixedBodyRoutePlan


type TendonWrapKind = Literal["sphere", "cylinder"]
type TendonMassFactor = PreparedSparseArticulatedMass | PreparedArticulatedMass


# ---------------------------------------------------------------------------
# Validation helpers.
# ---------------------------------------------------------------------------


def _tendon_float_vector(
    value: ArrayLike,
    count: int,
    name: str,
    /,
    *,
    allow_inf: bool = False,
    nonnegative: bool = False,
) -> np.ndarray:
    raw = np.asarray(value)
    if np.issubdtype(raw.dtype, np.bool_):
        raise TypeError(f"{name} must be numeric.")
    arr = raw.astype(np.float64, copy=False)
    if arr.ndim == 0:
        arr = np.full((count,), arr, dtype=np.float64)
    elif arr.shape != (count,):
        raise ValueError(f"{name} must be scalar or have shape ({count},).")
    if np.any(np.isnan(arr)):
        raise ValueError(f"{name} must not contain NaN.")
    if not allow_inf and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite.")
    if nonnegative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def _validate_tendon_limits(lower: np.ndarray, upper: np.ndarray, /) -> None:
    if np.any(lower == np.inf) or np.any(upper == -np.inf):
        raise ValueError(
            "Tendon lower_limit cannot be +inf and upper_limit cannot be -inf."
        )
    if np.any(lower > upper):
        raise ValueError("Tendon lower_limit must not exceed upper_limit.")


def _validate_tendon_names(
    names: Sequence[str] | None, count: int, prefix: str, /
) -> tuple[str, ...]:
    if names is None:
        return tuple(f"{prefix}-{idx}" for idx in range(count))
    if isinstance(names, (str, bytes)):
        raise TypeError("tendon_names must be a sequence of strings.")
    resolved = tuple(str(item).strip() for item in names)
    if len(resolved) != count or any(not item for item in resolved):
        raise ValueError("tendon_names must provide one nonempty name per tendon.")
    if len(set(resolved)) != count:
        raise ValueError("tendon_names must be unique.")
    return resolved


# ---------------------------------------------------------------------------
# Canonical constraint row assembly shared by fixed and spatial tendons.
# ---------------------------------------------------------------------------


@final
class TendonConstraintRows(StrictModule):
    """Canonical spring and unilateral limit constraint rows for coupled solvers.

    Spring rows encode implicit backward-Euler Kelvin-Voigt compliance
    ``J v_1 + spring_compliance * p + spring_free_bias = 0`` with impulse bounds
    ``[spring_impulse_lower, spring_impulse_upper]`` (bilateral for fixed
    tendons, tensile-only ``p <= 0`` when ``tensile_only=True``).

    Limit rows are ordered ``(tendon, side)`` with ``side 0`` for lower limits
    (``J_lo = +J``, ``gap = u - lower_limit``) and ``side 1`` for upper limits
    (``J_hi = -J``, ``gap = upper_limit - u``), retaining active limit velocity
    damping ``limit_compliance = 1 / (h * (h * k_lim + d_lim))`` whenever
    compliant or ``0`` when hard (``limit_stiffness == inf``).
    """

    spring_jacobian: Array
    spring_compliance: Array
    spring_free_bias: Array
    spring_impulse_lower: Array
    spring_impulse_upper: Array
    spring_active: Array
    limit_jacobian: Array
    limit_gap: Array
    limit_compliance: Array
    limit_free_bias: Array
    limit_active: Array
    limit_valid: Array
    effective_inverse_mass: Array
    lengths: Array
    length_rates: Array
    finite: Array
    successful: Array

    @property
    def tendon_count(self) -> int:
        return self.lengths.shape[0]

    @property
    def limit_row_count(self) -> int:
        return self.limit_gap.shape[0]


def _assemble_tendon_constraint_rows(
    jacobian: Array,
    lengths: Array,
    length_rates: Array,
    effective_inverse_mass: Array,
    rest_length: Array,
    lower_limit: Array,
    upper_limit: Array,
    stiffness: Array,
    damping: Array,
    limit_stiffness: Array,
    limit_damping: Array,
    route_mask: Array,
    step_size: Array,
    activation_margin: float,
    *,
    tensile_only: bool,
    geometry_ok: Array,
) -> TendonConstraintRows:
    """Build canonical spring + damped unilateral limit rows for ``T`` tendons."""

    dtype = lengths.dtype
    count, nv = jacobian.shape
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)

    dt_valid = jnp.isfinite(step_size) & (step_size > zero)
    safe_dt = domain_guard(dt_valid, step_size, one)
    k_s = stiffness.astype(dtype)
    d_s = damping.astype(dtype)
    rest = rest_length.astype(dtype)

    # Implicit spring-damper: J v_1 + c_s p + b_s = 0 with p = -h * T.
    rate_gain_s = d_s + safe_dt * k_s
    spring_active = route_mask & dt_valid & (rate_gain_s > zero)
    safe_rg_s = domain_guard(spring_active, rate_gain_s, one)
    spring_comp = jnp.where(spring_active, one / (safe_dt * safe_rg_s), zero)
    spring_bias = jnp.where(spring_active, (k_s / safe_rg_s) * (lengths - rest), zero)
    spring_lo = jnp.where(spring_active, neg_inf, zero)
    spring_hi = jnp.where(spring_active, zero if tensile_only else inf, zero)

    # Unilateral lower/upper limits (2 * T rows) keeping limit velocity damping active!
    lo_lim = lower_limit.astype(dtype)
    hi_lim = upper_limit.astype(dtype)
    lo_valid = route_mask & jnp.isfinite(lo_lim)
    hi_valid = route_mask & jnp.isfinite(hi_lim)
    safe_lo = jnp.where(lo_valid, lo_lim, zero)
    safe_hi = jnp.where(hi_valid, hi_lim, zero)
    gap_lo = jnp.where(lo_valid, lengths - safe_lo, zero)
    gap_hi = jnp.where(hi_valid, safe_hi - lengths, zero)
    limit_gap = jnp.stack((gap_lo, gap_hi), axis=-1).reshape((2 * count,))
    limit_valid = jnp.stack((lo_valid, hi_valid), axis=-1).reshape((2 * count,))

    j_pairs = jnp.stack((jacobian, -jacobian), axis=1).reshape((2 * count, nv))
    limit_jacobian = jnp.where(limit_valid[:, None], j_pairs, zero)

    k_lim = jnp.repeat(limit_stiffness.astype(dtype), 2)
    d_lim = jnp.repeat(limit_damping.astype(dtype), 2)
    is_hard = jnp.isposinf(k_lim)
    safe_k_lim = jnp.where(is_hard, zero, k_lim)
    rate_gain_l = d_lim + safe_dt * safe_k_lim
    is_compliant = (~is_hard) & (rate_gain_l > zero)
    safe_rg_l = domain_guard(is_compliant, rate_gain_l, one)

    # Hard limit: c = 0, b = gap / h.
    # Compliant damped limit: c = 1 / (h * (h * k_lim + d_lim)), b = (k_lim / (h * k_lim + d_lim)) * gap.
    limit_comp = jnp.where(
        limit_valid & dt_valid,
        jnp.where(
            is_hard,
            zero,
            jnp.where(is_compliant, one / (safe_dt * safe_rg_l), zero),
        ),
        zero,
    )
    limit_bias = jnp.where(
        limit_valid & dt_valid,
        jnp.where(
            is_hard,
            limit_gap / safe_dt,
            jnp.where(is_compliant, (safe_k_lim / safe_rg_l) * limit_gap, zero),
        ),
        zero,
    )
    margin_arr = jnp.asarray(activation_margin, dtype=dtype)
    limit_enabled = limit_valid & (is_hard | is_compliant) & dt_valid
    limit_active = limit_enabled & (limit_gap <= margin_arr)

    finite = (
        jnp.all(jnp.isfinite(jacobian))
        & jnp.all(jnp.isfinite(lengths))
        & jnp.all(jnp.isfinite(length_rates))
        & jnp.all(jnp.isfinite(effective_inverse_mass))
        & jnp.all(jnp.isfinite(spring_comp))
        & jnp.all(jnp.isfinite(spring_bias))
        & jnp.all(jnp.isfinite(limit_gap))
        & jnp.all(jnp.isfinite(limit_comp))
        & jnp.all(jnp.isfinite(limit_bias))
        & jnp.isfinite(step_size)
    )
    successful = finite & dt_valid & geometry_ok
    return TendonConstraintRows(
        jnp.where(route_mask[:, None], jacobian, zero),
        spring_comp,
        spring_bias,
        spring_lo,
        spring_hi,
        spring_active,
        limit_jacobian,
        limit_gap,
        limit_comp,
        limit_bias,
        limit_active,
        limit_valid,
        effective_inverse_mass,
        lengths,
        length_rates,
        finite,
        successful,
    )


# ---------------------------------------------------------------------------
# Fixed Tendons: u_k(q) = offset_k + sum_j c_{k,j} q_j.
# ---------------------------------------------------------------------------


@final
class FixedTendonPlan(StrictModule, NonTrainableState):
    """Static CSR plan for affine joint-space fixed tendons.

    Tendon ``k`` evaluates ``u_k(q) = offset_k + sum_{j in slot_k} c_{k,j} q_j``
    over scalar articulation joints (hinge/prismatic), with bilateral spring
    stiffness/damping and unilateral lower/upper limits with active limit
    velocity damping.
    """

    joint_ids: Array
    coefficients: Array
    offset: Array
    rest_length: Array
    lower_limit: Array
    upper_limit: Array
    stiffness: Array
    damping: Array
    limit_stiffness: Array
    limit_damping: Array
    joint_offsets: tuple[int, ...] = eqx.field(static=True)
    tendon_names: tuple[str, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_offsets: Sequence[int],
        joint_ids: ArrayLike,
        coefficients: ArrayLike,
        /,
        *,
        tendon_names: Sequence[str] | None = None,
        offset: ArrayLike = 0.0,
        rest_length: ArrayLike = 0.0,
        lower_limit: ArrayLike = -np.inf,
        upper_limit: ArrayLike = np.inf,
        stiffness: ArrayLike = 0.0,
        damping: ArrayLike = 0.0,
        limit_stiffness: ArrayLike = np.inf,
        limit_damping: ArrayLike = 0.0,
        plan_id: str | None = None,
    ) -> None:
        if isinstance(joint_offsets, (str, bytes)):
            raise TypeError("joint_offsets must be a sequence of integers.")
        offsets: list[int] = []
        for val in joint_offsets:
            if isinstance(val, bool) or not isinstance(val, Integral):
                raise TypeError("joint_offsets must contain integers.")
            offsets.append(int(val))
        if len(offsets) < 2 or offsets[0] != 0:
            raise ValueError(
                "joint_offsets must be CSR offsets starting at 0 with at least one tendon."
            )
        if any(b <= a for a, b in zip(offsets[:-1], offsets[1:])):
            raise ValueError(
                "joint_offsets must be strictly increasing (at least one joint per tendon)."
            )
        ids_raw = np.asarray(joint_ids)
        if ids_raw.ndim != 1:
            raise ValueError("joint_ids must be a rank-1 integer array.")
        if np.issubdtype(ids_raw.dtype, np.bool_) or not np.issubdtype(
            ids_raw.dtype, np.integer
        ):
            raise TypeError("joint_ids must contain integer joint IDs.")
        ids = ids_raw.astype(np.int64, copy=False)
        if offsets[-1] != ids.size:
            raise ValueError("Final joint_offsets entry must equal len(joint_ids).")
        coeffs = _tendon_float_vector(coefficients, ids.size, "coefficients")

        count = len(offsets) - 1
        names = _validate_tendon_names(tendon_names, count, "fixed-tendon")
        off = _tendon_float_vector(offset, count, "offset")
        rest = _tendon_float_vector(rest_length, count, "rest_length")
        lo = _tendon_float_vector(lower_limit, count, "lower_limit", allow_inf=True)
        hi = _tendon_float_vector(upper_limit, count, "upper_limit", allow_inf=True)
        _validate_tendon_limits(lo, hi)
        k_s = _tendon_float_vector(stiffness, count, "stiffness", nonnegative=True)
        d_s = _tendon_float_vector(damping, count, "damping", nonnegative=True)
        k_l = _tendon_float_vector(
            limit_stiffness, count, "limit_stiffness", allow_inf=True, nonnegative=True
        )
        d_l = _tendon_float_vector(
            limit_damping, count, "limit_damping", nonnegative=True
        )

        generated = canonical_fingerprint(
            {
                "kind": "fixed-tendon-plan",
                "tendon_names": list(names),
                "joint_offsets": offsets,
                "values": array_tree_fingerprint(
                    {
                        "joint_ids": ids,
                        "coefficients": coeffs,
                        "offset": off,
                        "rest_length": rest,
                        "lower_limit": lo,
                        "upper_limit": hi,
                        "stiffness": k_s,
                        "damping": d_s,
                        "limit_stiffness": k_l,
                        "limit_damping": d_l,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.joint_ids = jnp.asarray(ids)
        self.coefficients = jnp.asarray(coeffs)
        self.offset = jnp.asarray(off)
        self.rest_length = jnp.asarray(rest)
        self.lower_limit = jnp.asarray(lo)
        self.upper_limit = jnp.asarray(hi)
        self.stiffness = jnp.asarray(k_s)
        self.damping = jnp.asarray(d_s)
        self.limit_stiffness = jnp.asarray(k_l)
        self.limit_damping = jnp.asarray(d_l)
        self.joint_offsets = tuple(offsets)
        self.tendon_names = names
        self.plan_id = identifier

    @property
    def tendon_count(self) -> int:
        return len(self.tendon_names)

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> PreparedFixedTendon:
        return PreparedFixedTendon(self, articulation)


@final
class PreparedFixedTendon(StrictModule, NonTrainableState):
    """Fixed tendons bound to scalar articulation DOFs with exact coupled mass."""

    plan: FixedTendonPlan
    q_dof_indices: Array
    v_dof_indices: Array
    coefficients: Array
    slot_mask: Array
    jacobian_matrix: Array
    nq: int = eqx.field(static=True)
    nv: int = eqx.field(static=True)
    articulation_id: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: FixedTendonPlan,
        articulation: PreparedReducedArticulation,
        /,
    ) -> None:
        q_flat, v_flat, _ = reduced_scalar_joint_coordinate_dofs(
            articulation, np.asarray(plan.joint_ids, dtype=np.int64), "Fixed tendon"
        )
        coeffs_flat = np.asarray(plan.coefficients, dtype=np.float64)
        count = plan.tendon_count
        max_slots = max(
            b - a for a, b in zip(plan.joint_offsets[:-1], plan.joint_offsets[1:])
        )
        dtype = np.dtype(articulation.reference_position.dtype)
        q_table = np.full((count, max_slots), -1, dtype=np.int32)
        v_table = np.full((count, max_slots), -1, dtype=np.int32)
        c_table = np.zeros((count, max_slots), dtype=dtype)
        m_table = np.zeros((count, max_slots), dtype=np.bool_)
        jac = np.zeros((count, articulation.nv), dtype=dtype)
        for t_idx, (start, stop) in enumerate(
            zip(plan.joint_offsets[:-1], plan.joint_offsets[1:])
        ):
            width = stop - start
            q_table[t_idx, :width] = q_flat[start:stop]
            v_table[t_idx, :width] = v_flat[start:stop]
            c_table[t_idx, :width] = coeffs_flat[start:stop].astype(dtype)
            m_table[t_idx, :width] = True
            for slot in range(start, stop):
                jac[t_idx, int(v_flat[slot])] += coeffs_flat[slot]

        self.plan = plan
        self.q_dof_indices = jnp.asarray(q_table)
        self.v_dof_indices = jnp.asarray(v_table)
        self.coefficients = jnp.asarray(c_table)
        self.slot_mask = jnp.asarray(m_table)
        self.jacobian_matrix = jnp.asarray(jac)
        self.nq = articulation.nq
        self.nv = articulation.nv
        self.articulation_id = articulation.prepared_id
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-fixed-tendon",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
            }
        )

    @property
    def tendon_count(self) -> int:
        return self.plan.tendon_count

    def lengths(self, lifted_configuration: ArrayLike, /) -> Array:
        """Evaluate ``u_k(q) = offset_k + sum_j c_{k,j} q_j``."""

        q = jnp.asarray(lifted_configuration)
        if q.shape != (self.nq,) or not jnp.issubdtype(q.dtype, jnp.floating):
            raise ValueError(
                f"lifted_configuration must be a floating vector of shape {(self.nq,)}."
            )
        dtype = q.dtype
        safe_q = jnp.clip(self.q_dof_indices, 0, max(self.nq - 1, 0))
        q_vals = jnp.where(self.slot_mask, q[safe_q], jnp.asarray(0.0, dtype=dtype))
        return self.plan.offset.astype(dtype) + jnp.sum(
            self.coefficients.astype(dtype) * q_vals, axis=-1
        )

    def length_rates(self, generalized_velocity: ArrayLike, /) -> Array:
        """Evaluate ``u_dot_k = J_k v``."""

        v = jnp.asarray(generalized_velocity)
        if v.shape != (self.nv,) or not jnp.issubdtype(v.dtype, jnp.floating):
            raise ValueError(
                f"generalized_velocity must be a floating vector of shape {(self.nv,)}."
            )
        dtype = v.dtype
        safe_v = jnp.clip(self.v_dof_indices, 0, max(self.nv - 1, 0))
        v_vals = jnp.where(self.slot_mask, v[safe_v], jnp.asarray(0.0, dtype=dtype))
        return jnp.sum(self.coefficients.astype(dtype) * v_vals, axis=-1)

    def jacobian(self, dtype: DTypeLike | None = None, /) -> Array:
        """Return exact constant fixed-tendon Jacobian ``J in R^{T x nv}``."""

        if dtype is None:
            return self.jacobian_matrix
        return self.jacobian_matrix.astype(np.dtype(dtype))

    def whiten(self, sparse_mass: PreparedSparseArticulatedMass, /) -> MassWhitenedRows:
        """Whiten all fixed tendon rows in ``O(T * k * depth)`` via sparse DOF indices."""

        if not isinstance(sparse_mass, PreparedSparseArticulatedMass):
            raise TypeError("sparse_mass must be PreparedSparseArticulatedMass.")
        if sparse_mass.topology.articulation_id != self.articulation_id:
            raise ValueError("Sparse articulated mass does not match articulation.")
        return whiten_constraint_rows(
            sparse_mass,
            dof_indices=self.v_dof_indices,
            dof_weights=self.coefficients,
            dof_mask=self.slot_mask,
        )

    def effective_inverse_mass(
        self,
        mass: TendonMassFactor,
        /,
        *,
        articulation: PreparedReducedArticulation | None = None,
        configuration: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Compute exact coupled ``r_k = J_k M̃⁻¹ J_kᵀ`` (no 1/N approximation)."""

        if isinstance(mass, PreparedSparseArticulatedMass):
            whitened = self.whiten(mass)
            r = whitened.diagonal_blocks[:, 0, 0]
            ok = mass.successful & whitened.finite
            if configuration is not None:
                ok = ok & mass.is_current(configuration)
            return r, ok
        if isinstance(mass, PreparedArticulatedMass):
            if articulation is None or configuration is None:
                raise ValueError(
                    "PreparedArticulatedMass requires articulation and configuration."
                )
            if mass.binding.articulation_id != self.articulation_id:
                raise ValueError("Prepared articulated mass does not match articulation.")
            j_mat = self.jacobian_matrix
            res = mass.apply_inverse(
                articulation,
                configuration,
                j_mat.T,
                rhs_axis=1,
                diagonal_augmentation=mass.binding.diagonal_augmentation,
            )
            r = jnp.sum(j_mat * res.value.T, axis=-1)
            return r, res.successful
        raise TypeError(
            "mass must be PreparedSparseArticulatedMass or PreparedArticulatedMass."
        )

    def evaluate_forces(
        self,
        lifted_configuration: ArrayLike,
        generalized_velocity: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        """Evaluate explicit spring-damper tension ``T`` and generalized effort ``-Jᵀ T``."""

        u = self.lengths(lifted_configuration)
        u_dot = self.length_rates(generalized_velocity)
        dtype = u.dtype
        tension = (
            self.plan.stiffness.astype(dtype) * (u - self.plan.rest_length.astype(dtype))
            + self.plan.damping.astype(dtype) * u_dot
        )
        effort = -contract("tn,t->n", self.jacobian_matrix.astype(dtype), tension)
        return effort, tension

    def constraint_rows(
        self,
        lifted_configuration: ArrayLike,
        generalized_velocity: ArrayLike,
        step_size: ArrayLike,
        mass: TendonMassFactor,
        /,
        *,
        articulation: PreparedReducedArticulation | None = None,
        activation_margin: float = 0.0,
    ) -> TendonConstraintRows:
        """Assemble canonical spring and damped unilateral limit rows with exact ``r_k``."""

        if (
            isinstance(activation_margin, bool)
            or not math.isfinite(float(activation_margin))
            or float(activation_margin) < 0.0
        ):
            raise ValueError("activation_margin must be finite and nonnegative.")
        u = self.lengths(lifted_configuration)
        u_dot = self.length_rates(generalized_velocity)
        dtype = u.dtype
        dt = jnp.asarray(step_size, dtype=dtype)
        if dt.shape != ():
            raise ValueError("step_size must be scalar.")
        r_k, mass_ok = self.effective_inverse_mass(
            mass,
            articulation=articulation,
            configuration=lifted_configuration,
        )
        route_mask = jnp.ones((self.tendon_count,), dtype=jnp.bool_)
        return _assemble_tendon_constraint_rows(
            self.jacobian_matrix.astype(dtype),
            u,
            u_dot,
            r_k.astype(dtype),
            self.plan.rest_length,
            self.plan.lower_limit,
            self.plan.upper_limit,
            self.plan.stiffness,
            self.plan.damping,
            self.plan.limit_stiffness,
            self.plan.limit_damping,
            route_mask,
            dt,
            float(activation_margin),
            tensile_only=False,
            geometry_ok=mass_ok,
        )


# ---------------------------------------------------------------------------
# Spatial Tendons with Body-Attached Sphere & 3D Helical Cylinder Wraps.
# ---------------------------------------------------------------------------


def _parse_wrap_bindings(
    segment_indices: Sequence[int],
    body_ids: Sequence[int],
    kinds: Sequence[TendonWrapKind],
    /,
) -> tuple[list[int], list[int], tuple[TendonWrapKind, ...]]:
    if (
        isinstance(segment_indices, (str, bytes))
        or isinstance(body_ids, (str, bytes))
        or isinstance(kinds, (str, bytes))
    ):
        raise TypeError(
            "segment_indices, body_ids, and kinds must be non-string sequences."
        )
    segs: list[int] = []
    for s in segment_indices:
        if isinstance(s, bool) or not isinstance(s, Integral):
            raise TypeError("segment_indices must contain integers.")
        if int(s) < 0:
            raise ValueError("segment_indices must be nonnegative.")
        segs.append(int(s))
    if len(set(segs)) != len(segs):
        raise ValueError("Each route segment may bind at most one wrap obstacle.")
    count = len(segs)
    bodies: list[int] = []
    for b in body_ids:
        if isinstance(b, bool) or not isinstance(b, Integral):
            raise TypeError("body_ids must contain integer body IDs.")
        bodies.append(int(b))
    if len(bodies) != count:
        raise ValueError("body_ids must match segment_indices length.")
    parsed_kinds = tuple(parse(k, TendonWrapKind, "kinds") for k in kinds)
    if len(parsed_kinds) != count:
        raise ValueError("kinds must match segment_indices length.")
    return segs, bodies, parsed_kinds


def _normalize_wrap_axes(
    local_axes: ArrayLike | None,
    parsed_kinds: tuple[TendonWrapKind, ...],
    count: int,
    /,
) -> np.ndarray:
    if local_axes is None:
        return np.broadcast_to(
            np.asarray((0.0, 0.0, 1.0), dtype=np.float64), (count, 3)
        ).copy()
    axes = np.array(local_axes, dtype=np.float64, copy=True)
    if axes.shape != (count, 3) or not np.all(np.isfinite(axes)):
        raise ValueError(f"local_axes must be finite with shape {(count, 3)}.")
    norms = np.linalg.norm(axes, axis=-1)
    eps = np.finfo(np.float64).eps
    for idx, kind in enumerate(parsed_kinds):
        if kind == "cylinder":
            if norms[idx] <= eps:
                raise ValueError("Cylinder local_axes must be nonzero.")
            axes[idx] = axes[idx] / norms[idx]
        elif norms[idx] > eps:
            axes[idx] = axes[idx] / norms[idx]
        else:
            axes[idx] = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    return axes


def _normalize_wrap_sides(
    side_directions: ArrayLike | None,
    count: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    if side_directions is None:
        return np.zeros((count, 3), dtype=np.float64), np.zeros((count,), dtype=np.bool_)
    sides = np.array(side_directions, dtype=np.float64, copy=True)
    if sides.shape != (count, 3) or not np.all(np.isfinite(sides)):
        raise ValueError(f"side_directions must be finite with shape {(count, 3)}.")
    side_norms = np.linalg.norm(sides, axis=-1)
    has_side = side_norms > np.finfo(np.float64).eps
    safe_sn = np.where(has_side, side_norms, 1.0)
    normalized = np.where(has_side[:, None], sides / safe_sn[:, None], 0.0)
    return normalized, has_side


@final
class TendonWrapPlan(StrictModule, NonTrainableState):
    """Body-attached sphere and cylinder wrap obstacles bound to route segments."""

    local_centers: Array
    local_axes: Array
    radii: Array
    side_directions: Array
    has_side: Array
    segment_indices: tuple[int, ...] = eqx.field(static=True)
    body_ids: tuple[int, ...] = eqx.field(static=True)
    kinds: tuple[TendonWrapKind, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        segment_indices: Sequence[int],
        body_ids: Sequence[int],
        kinds: Sequence[TendonWrapKind],
        local_centers: ArrayLike,
        radii: ArrayLike,
        /,
        *,
        local_axes: ArrayLike | None = None,
        side_directions: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        segs, bodies, parsed_kinds = _parse_wrap_bindings(
            segment_indices, body_ids, kinds
        )
        count = len(segs)
        centers = np.array(local_centers, dtype=np.float64, copy=True)
        if centers.shape != (count, 3) or not np.all(np.isfinite(centers)):
            raise ValueError(f"local_centers must be finite with shape {(count, 3)}.")
        rad = _tendon_float_vector(radii, count, "radii")
        if np.any(rad <= 0.0):
            raise ValueError("Wrap radii must be strictly positive.")
        axes = _normalize_wrap_axes(local_axes, parsed_kinds, count)
        sides, has_side = _normalize_wrap_sides(side_directions, count)

        generated = canonical_fingerprint(
            {
                "kind": "tendon-wrap-plan",
                "segment_indices": segs,
                "body_ids": bodies,
                "kinds": list(parsed_kinds),
                "values": array_tree_fingerprint(
                    {
                        "local_centers": centers,
                        "local_axes": axes,
                        "radii": rad,
                        "side_directions": sides,
                        "has_side": has_side,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.local_centers = jnp.asarray(centers)
        self.local_axes = jnp.asarray(axes)
        self.radii = jnp.asarray(rad)
        self.side_directions = jnp.asarray(sides)
        self.has_side = jnp.asarray(has_side)
        self.segment_indices = tuple(segs)
        self.body_ids = tuple(bodies)
        self.kinds = parsed_kinds
        self.plan_id = identifier

    @property
    def wrap_count(self) -> int:
        return len(self.segment_indices)


@final
class SpatialTendonPlan(StrictModule, NonTrainableState):
    """Spatial tendon plan combining a ``FixedBodyRoutePlan`` and optional wraps."""

    route_plan: FixedBodyRoutePlan
    wraps: TendonWrapPlan | None
    offset: Array
    rest_length: Array
    lower_limit: Array
    upper_limit: Array
    stiffness: Array
    damping: Array
    limit_stiffness: Array
    limit_damping: Array
    tensile_only: bool = eqx.field(static=True)
    minimum_segment_length_m: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        route_plan: FixedBodyRoutePlan,
        /,
        *,
        wraps: TendonWrapPlan | None = None,
        offset: ArrayLike = 0.0,
        rest_length: ArrayLike = 0.0,
        lower_limit: ArrayLike = -np.inf,
        upper_limit: ArrayLike = np.inf,
        stiffness: ArrayLike = 0.0,
        damping: ArrayLike = 0.0,
        limit_stiffness: ArrayLike = np.inf,
        limit_damping: ArrayLike = 0.0,
        tensile_only: bool = True,
        minimum_segment_length_m: float = 1.0e-10,
        plan_id: str | None = None,
    ) -> None:
        from ...applications.robotics._fixed_body_route import FixedBodyRoutePlan

        if not isinstance(route_plan, FixedBodyRoutePlan):
            raise TypeError("route_plan must be FixedBodyRoutePlan.")
        if wraps is not None:
            if not isinstance(wraps, TendonWrapPlan):
                raise TypeError("wraps must be TendonWrapPlan or None.")
            for seg in wraps.segment_indices:
                if seg >= route_plan.segment_capacity:
                    raise ValueError(
                        f"Wrap segment index {seg} exceeds route segment_capacity "
                        f"{route_plan.segment_capacity}."
                    )
        if not isinstance(tensile_only, bool):
            raise TypeError("tensile_only must be a bool.")
        min_seg = float(minimum_segment_length_m)
        if not math.isfinite(min_seg) or min_seg <= 0.0:
            raise ValueError("minimum_segment_length_m must be positive and finite.")
        count = route_plan.route_capacity
        off = _tendon_float_vector(offset, count, "offset")
        rest = _tendon_float_vector(rest_length, count, "rest_length")
        lo = _tendon_float_vector(lower_limit, count, "lower_limit", allow_inf=True)
        hi = _tendon_float_vector(upper_limit, count, "upper_limit", allow_inf=True)
        _validate_tendon_limits(lo, hi)
        k_s = _tendon_float_vector(stiffness, count, "stiffness", nonnegative=True)
        d_s = _tendon_float_vector(damping, count, "damping", nonnegative=True)
        k_l = _tendon_float_vector(
            limit_stiffness, count, "limit_stiffness", allow_inf=True, nonnegative=True
        )
        d_l = _tendon_float_vector(
            limit_damping, count, "limit_damping", nonnegative=True
        )
        generated = canonical_fingerprint(
            {
                "kind": "spatial-tendon-plan",
                "route_plan": route_plan.plan_id,
                "wraps": None if wraps is None else wraps.plan_id,
                "tensile_only": tensile_only,
                "minimum_segment_length_m": min_seg.hex(),
                "values": array_tree_fingerprint(
                    {
                        "offset": off,
                        "rest_length": rest,
                        "lower_limit": lo,
                        "upper_limit": hi,
                        "stiffness": k_s,
                        "damping": d_s,
                        "limit_stiffness": k_l,
                        "limit_damping": d_l,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.route_plan = route_plan
        self.wraps = wraps
        self.offset = jnp.asarray(off)
        self.rest_length = jnp.asarray(rest)
        self.lower_limit = jnp.asarray(lo)
        self.upper_limit = jnp.asarray(hi)
        self.stiffness = jnp.asarray(k_s)
        self.damping = jnp.asarray(d_s)
        self.limit_stiffness = jnp.asarray(k_l)
        self.limit_damping = jnp.asarray(d_l)
        self.tensile_only = tensile_only
        self.minimum_segment_length_m = min_seg
        self.plan_id = identifier

    @property
    def tendon_count(self) -> int:
        return self.route_plan.route_capacity

    def prepare(
        self,
        articulation: PreparedReducedArticulation,
        local_positions_m: ArrayLike,
        /,
    ) -> PreparedSpatialTendon:
        return PreparedSpatialTendon(self, articulation, local_positions_m)


def _segment_wrapped_lengths(
    start_points: Array,
    stop_points: Array,
    wrap_centers: Array,
    wrap_axes: Array,
    wrap_radii: Array,
    wrap_sides: Array,
    has_wrap: Array,
    is_cylinder: Array,
    has_side: Array,
    min_seg_len: float,
    /,
) -> tuple[Array, Array, Array]:
    """Compute C1-smooth geodesic segment lengths over sphere & 3D helical cylinder wraps.

    Returns ``(segment_lengths, wrap_active, endpoint_inside)`` of shape ``(S,)``.
    """

    dtype = start_points.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two_pi = jnp.asarray(2.0 * math.pi, dtype=dtype)
    min_sq = jnp.asarray(min_seg_len * min_seg_len, dtype=dtype)

    seg_vec = stop_points - start_points
    seg_sq = jnp.sum(seg_vec * seg_vec, axis=-1)
    seg_nondeg = seg_sq > min_sq
    straight_len = jnp.where(
        seg_nondeg, jnp.sqrt(domain_guard(seg_nondeg, seg_sq, one)), zero
    )

    a = start_points - wrap_centers
    b = stop_points - wrap_centers
    z_a = jnp.sum(a * wrap_axes, axis=-1)
    z_b = jnp.sum(b * wrap_axes, axis=-1)
    dz = jnp.where(is_cylinder, z_b - z_a, zero)
    a_proj = jnp.where(is_cylinder[:, None], a - z_a[:, None] * wrap_axes, a)
    b_proj = jnp.where(is_cylinder[:, None], b - z_b[:, None] * wrap_axes, b)
    side_proj = jnp.where(
        is_cylinder[:, None],
        wrap_sides - jnp.sum(wrap_sides * wrap_axes, axis=-1, keepdims=True) * wrap_axes,
        wrap_sides,
    )

    d_a = safe_norm(a_proj, axis=-1)
    d_b = safe_norm(b_proj, axis=-1)
    p_seg = b_proj - a_proj
    p_seg_sq = jnp.sum(p_seg * p_seg, axis=-1)
    p_nz = p_seg_sq > min_sq
    safe_p_sq = domain_guard(p_nz, p_seg_sq, one)
    t_star = jnp.clip(-jnp.sum(a_proj * p_seg, axis=-1) / safe_p_sq, zero, one)
    closest = a_proj + t_star[:, None] * p_seg
    dist_seg = safe_norm(closest, axis=-1)

    outside_ends = (d_a > wrap_radii) & (d_b > wrap_radii)
    endpoint_inside = has_wrap & (~outside_ends)
    wrong_side = has_side & (jnp.sum(closest * side_proj, axis=-1) < zero)
    wrap_active = has_wrap & outside_ends & ((dist_seg < wrap_radii) | wrong_side)

    r_sq = wrap_radii * wrap_radii
    l1_sq = jnp.maximum(d_a * d_a - r_sq, zero)
    l2_sq = jnp.maximum(d_b * d_b - r_sq, zero)
    l1 = jnp.where(wrap_active, jnp.sqrt(domain_guard(wrap_active, l1_sq, one)), zero)
    l2 = jnp.where(wrap_active, jnp.sqrt(domain_guard(wrap_active, l2_sq, one)), zero)
    alpha_a = jnp.arctan2(l1, wrap_radii)
    alpha_b = jnp.arctan2(l2, wrap_radii)
    cross_norm = safe_norm(jnp.cross(a_proj, b_proj), axis=-1)
    dot_ab = jnp.sum(a_proj * b_proj, axis=-1)
    theta_short = jnp.arctan2(cross_norm, dot_ab)
    theta_eff = jnp.where(wrong_side, two_pi - theta_short, theta_short)
    phi_arc = jnp.maximum(theta_eff - alpha_a - alpha_b, zero)
    l_2d_wrap = l1 + l2 + wrap_radii * phi_arc
    l_wrap_3d = safe_norm(jnp.stack((l_2d_wrap, dz), axis=-1), axis=-1)
    lengths = jnp.where(wrap_active, l_wrap_3d, straight_len)
    return lengths, wrap_active, endpoint_inside


@final
class PreparedSpatialTendon(StrictModule, NonTrainableState):
    """Spatial tendons with exact manifold ``J_L(q)`` and pulley/wrap force pullback."""

    plan: SpatialTendonPlan
    articulation: PreparedReducedArticulation
    local_positions_m: Array
    wrap_local_centers: Array
    wrap_local_axes: Array
    wrap_radii: Array
    wrap_side_directions: Array
    segment_has_wrap: Array
    segment_is_cylinder: Array
    segment_has_side: Array
    segment_wrap_body_indices: Array
    point_body_indices: tuple[int, ...] = eqx.field(static=True)
    segment_start_indices: tuple[int, ...] = eqx.field(static=True)
    segment_stop_indices: tuple[int, ...] = eqx.field(static=True)
    segment_route_indices: tuple[int, ...] = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: SpatialTendonPlan,
        articulation: PreparedReducedArticulation,
        local_positions_m: ArrayLike,
        /,
    ) -> None:
        route_plan = plan.route_plan
        dtype = articulation.reference_position.dtype
        local = jnp.asarray(local_positions_m, dtype=dtype)
        if local.shape != (route_plan.point_capacity, 3):
            raise ValueError(
                f"local_positions_m must have shape {(route_plan.point_capacity, 3)}."
            )
        local_host = np.asarray(local)
        if not bool(np.all(np.isfinite(local_host))):
            raise ValueError("local_positions_m must be finite at preparation.")
        point_body_indices = tuple(
            articulation._body_index(body_id) for body_id in route_plan.body_ids
        )
        starts: list[int] = []
        stops: list[int] = []
        owners: list[int] = []
        for route, (begin, end) in enumerate(
            zip(route_plan.point_offsets[:-1], route_plan.point_offsets[1:])
        ):
            for point in range(begin, end - 1):
                starts.append(point)
                stops.append(point + 1)
                owners.append(route)
        seg_cap = route_plan.segment_capacity
        wrap_centers = np.zeros((seg_cap, 3), dtype=np.dtype(dtype))
        wrap_axes = np.broadcast_to(
            np.asarray((0.0, 0.0, 1.0), dtype=np.dtype(dtype)), (seg_cap, 3)
        ).copy()
        wrap_radii = np.ones((seg_cap,), dtype=np.dtype(dtype))
        wrap_sides = np.zeros((seg_cap, 3), dtype=np.dtype(dtype))
        has_wrap = np.zeros((seg_cap,), dtype=np.bool_)
        is_cyl = np.zeros((seg_cap,), dtype=np.bool_)
        has_side = np.zeros((seg_cap,), dtype=np.bool_)
        wrap_body_idx = np.zeros((seg_cap,), dtype=np.int32)

        if plan.wraps is not None:
            w = plan.wraps
            w_centers = np.asarray(w.local_centers, dtype=np.dtype(dtype))
            w_axes = np.asarray(w.local_axes, dtype=np.dtype(dtype))
            w_radii = np.asarray(w.radii, dtype=np.dtype(dtype))
            w_sides = np.asarray(w.side_directions, dtype=np.dtype(dtype))
            w_has_side = np.asarray(w.has_side, dtype=np.bool_)
            for idx, (seg, bid, kind) in enumerate(
                zip(w.segment_indices, w.body_ids, w.kinds, strict=True)
            ):
                b_idx = articulation._body_index(bid)
                wrap_centers[seg] = w_centers[idx]
                wrap_axes[seg] = w_axes[idx]
                wrap_radii[seg] = w_radii[idx]
                wrap_sides[seg] = w_sides[idx]
                has_wrap[seg] = True
                match kind:
                    case "sphere":
                        is_cyl[seg] = False
                    case "cylinder":
                        is_cyl[seg] = True
                    case unknown:
                        assert_never(unknown)
                has_side[seg] = bool(w_has_side[idx])
                wrap_body_idx[seg] = b_idx

        self.plan = plan
        self.articulation = articulation
        self.local_positions_m = local
        self.wrap_local_centers = jnp.asarray(wrap_centers)
        self.wrap_local_axes = jnp.asarray(wrap_axes)
        self.wrap_radii = jnp.asarray(wrap_radii)
        self.wrap_side_directions = jnp.asarray(wrap_sides)
        self.segment_has_wrap = jnp.asarray(has_wrap)
        self.segment_is_cylinder = jnp.asarray(is_cyl)
        self.segment_has_side = jnp.asarray(has_side)
        self.segment_wrap_body_indices = jnp.asarray(wrap_body_idx)
        self.point_body_indices = point_body_indices
        self.segment_start_indices = tuple(starts)
        self.segment_stop_indices = tuple(stops)
        self.segment_route_indices = tuple(owners)
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-spatial-tendon",
                "plan": plan.plan_id,
                "articulation": articulation.prepared_id,
                "local_positions_m": array_tree_fingerprint(
                    {"local_positions_m": local_host}
                ),
            }
        )

    @property
    def tendon_count(self) -> int:
        return self.plan.tendon_count

    def _configuration(self, value: ArrayLike, /) -> Array:
        q = jnp.asarray(value, dtype=self.local_positions_m.dtype)
        if q.shape != (self.articulation.nq,):
            raise ValueError(f"configuration must have shape {(self.articulation.nq,)}.")
        return q

    def _velocity(self, value: ArrayLike, /) -> Array:
        v = jnp.asarray(value, dtype=self.local_positions_m.dtype)
        if v.shape != (self.articulation.nv,):
            raise ValueError(
                f"generalized_velocity must have shape {(self.articulation.nv,)}."
            )
        return v

    def _lengths_from_poses(
        self, position: Array, orientation: Array, /
    ) -> tuple[Array, Array, Array]:
        """Compute ``(tendon_lengths, wrap_active, endpoint_inside)`` from body poses."""

        dtype = position.dtype
        rotations = quaternion_rotation_matrix(orientation)
        p_body = jnp.asarray(self.point_body_indices, dtype=jnp.int32)
        world_pts = (
            contract("pij,pj->pi", rotations[p_body], self.local_positions_m)
            + position[p_body]
        )
        start = jnp.asarray(self.segment_start_indices, dtype=jnp.int32)
        stop = jnp.asarray(self.segment_stop_indices, dtype=jnp.int32)
        owner = jnp.asarray(self.segment_route_indices, dtype=jnp.int32)
        route_mask = jnp.asarray(self.plan.route_plan.route_mask, dtype=jnp.bool_)

        w_body = self.segment_wrap_body_indices
        w_rot = rotations[w_body]
        w_centers = (
            contract("sij,sj->si", w_rot, self.wrap_local_centers) + position[w_body]
        )
        w_axes = contract("sij,sj->si", w_rot, self.wrap_local_axes)
        w_sides = contract("sij,sj->si", w_rot, self.wrap_side_directions)

        seg_lens, wrap_active, endpoint_inside = _segment_wrapped_lengths(
            world_pts[start],
            world_pts[stop],
            w_centers,
            w_axes,
            self.wrap_radii,
            w_sides,
            self.segment_has_wrap,
            self.segment_is_cylinder,
            self.segment_has_side,
            self.plan.minimum_segment_length_m,
        )
        active_seg = route_mask[owner]
        zero = jnp.asarray(0.0, dtype=dtype)
        raw_lengths = (
            jnp.zeros((self.tendon_count,), dtype=dtype)
            .at[owner]
            .add(jnp.where(active_seg, seg_lens, zero))
        )
        lengths = jnp.where(
            route_mask, raw_lengths + self.plan.offset.astype(dtype), zero
        )
        return lengths, wrap_active, endpoint_inside

    def lengths(self, configuration: ArrayLike, /) -> Array:
        """Evaluate total wrapped spatial tendon lengths ``u_k(q)`` in m."""

        q = self._configuration(configuration)
        pos, orient = self.articulation._poses(q)
        return self._lengths_from_poses(pos, orient)[0]

    def body_wrenches(self, configuration: ArrayLike, tension: ArrayLike, /) -> Array:
        """Exact ``(capacity, 6)`` world body wrenches from tendon tensions ``T``.

        Applies exact ``-dL/d(pose) * T`` forces and torques to all endpoint
        links, all intermediate pulley links, and all wrap-obstacle bodies.
        """

        q = self._configuration(configuration)
        dtype = q.dtype
        t_arr = jnp.asarray(tension, dtype=dtype)
        if t_arr.shape != (self.tendon_count,):
            raise ValueError(f"tension must have shape {(self.tendon_count,)}.")
        pos, orient = self.articulation._poses(q)

        def lengths_only(p: Array, o: Array) -> Array:
            return self._lengths_from_poses(p, o)[0]

        _, vjp_fn = jax.vjp(lengths_only, pos, orient)
        f_pos, f_orient = vjp_fn(-t_arr)
        # Spatial quaternion tangent d(orient) = 0.5 * (0, omega) * orient =>
        # torque = 0.5 * (f_orient * conj(orient))_vec.
        torque = (
            jnp.asarray(0.5, dtype=dtype)
            * _quaternion_multiply(f_orient, _quaternion_conjugate(orient))[..., 1:]
        )
        return jnp.concatenate((f_pos, torque), axis=-1)

    def length_jacobian_operator(
        self, configuration: ArrayLike, /
    ) -> FunctionLinearOperator:
        """Matrix-free manifold length Jacobian ``J_L(q)`` valid for ``nq != nv``."""

        q = self._configuration(configuration)
        dtype = q.dtype
        articulation = self.articulation
        pos, orient = articulation._poses(q)
        half = jnp.asarray(0.5, dtype=dtype)
        topology = articulation._kinematic_topology()
        frames = None if articulation.is_scalar_fixed_tree else articulation.parent_frames

        def lengths_only(p: Array, o: Array) -> Array:
            return self._lengths_from_poses(p, o)[0]

        _, vjp_fn = jax.vjp(lengths_only, pos, orient)

        def action(generalized_velocity: Array) -> Array:
            twists = articulation._body_velocity_from_poses(
                generalized_velocity, pos, orient, configuration=q
            )
            d_pos = twists[:, :3]
            pure_omega = jnp.concatenate(
                (jnp.zeros((twists.shape[0], 1), dtype=dtype), twists[:, 3:]), axis=-1
            )
            d_orient = half * _quaternion_multiply(pure_omega, orient)
            return jax.jvp(lengths_only, (pos, orient), (d_pos, d_orient))[1]

        def transpose_action(route_covector: Array) -> Array:
            f_pos, f_orient = vjp_fn(route_covector)
            torque = (
                half
                * _quaternion_multiply(f_orient, _quaternion_conjugate(orient))[..., 1:]
            )
            wrench = jnp.concatenate((f_pos, torque), axis=-1)
            return articulated_body_velocity_transpose(
                topology,
                articulation.parent_axes,
                articulation.parent_anchors,
                pos,
                orient,
                wrench[None],
                velocity_size=articulation.nv,
                velocity_dtype=dtype,
                frames=frames,
                configuration=q,
                child_anchors=articulation.child_anchors,
            )[0]

        return FunctionLinearOperator(
            action,
            source=ArraySpace((articulation.nv,), dtype=dtype),
            target=ArraySpace((self.tendon_count,), dtype=dtype),
            transpose_action=transpose_action,
            operator_id=f"{self.prepared_id}:spatial-length-jacobian",
        )

    def length_jacobian(self, configuration: ArrayLike, /) -> Array:
        """Assemble exact manifold length Jacobian ``J_L(q) in R^{T x nv}``."""

        q = self._configuration(configuration)
        dtype = q.dtype
        op = self.length_jacobian_operator(q)
        basis = jnp.eye(self.tendon_count, dtype=dtype)
        return jax.vmap(op.transpose_mv)(basis)

    def length_rates(
        self, configuration: ArrayLike, generalized_velocity: ArrayLike, /
    ) -> Array:
        """Evaluate exact manifold length rates ``J_L(q) v`` in m/s."""

        q = self._configuration(configuration)
        v = self._velocity(generalized_velocity)
        return self.length_jacobian_operator(q).mv(v)

    def pullback_forces(self, configuration: ArrayLike, tension: ArrayLike, /) -> Array:
        """Exact generalized pulley/wrap forces ``Q = -J_L(q)ᵀ T`` in ``R^nv``."""

        q = self._configuration(configuration)
        t_arr = jnp.asarray(tension, dtype=q.dtype)
        if t_arr.shape != (self.tendon_count,):
            raise ValueError(f"tension must have shape {(self.tendon_count,)}.")
        return self.length_jacobian_operator(q).transpose_mv(-t_arr)

    def evaluate_forces(
        self, configuration: ArrayLike, generalized_velocity: ArrayLike, /
    ) -> tuple[Array, Array]:
        """Evaluate explicit spring-damper tension ``T`` and generalized force ``-J_Lᵀ T``."""

        q = self._configuration(configuration)
        v = self._velocity(generalized_velocity)
        dtype = q.dtype
        pos, orient = self.articulation._poses(q)
        u = self._lengths_from_poses(pos, orient)[0]
        op = self.length_jacobian_operator(q)
        u_dot = op.mv(v)
        route_mask = jnp.asarray(self.plan.route_plan.route_mask, dtype=jnp.bool_)
        raw_t = (
            self.plan.stiffness.astype(dtype) * (u - self.plan.rest_length.astype(dtype))
            + self.plan.damping.astype(dtype) * u_dot
        )
        zero = jnp.asarray(0.0, dtype=dtype)
        tension = jnp.where(
            route_mask,
            jnp.maximum(raw_t, zero) if self.plan.tensile_only else raw_t,
            zero,
        )
        effort = op.transpose_mv(-tension)
        return effort, tension

    def effective_inverse_mass(
        self,
        configuration: ArrayLike,
        mass: TendonMassFactor,
        /,
        *,
        jacobian: Array | None = None,
    ) -> tuple[Array, Array]:
        """Compute exact coupled ``r_k = J_{L,k} M̃⁻¹ J_{L,k}ᵀ``."""

        q = self._configuration(configuration)
        j_l = self.length_jacobian(q) if jacobian is None else jacobian
        if isinstance(mass, PreparedSparseArticulatedMass):
            if mass.topology.articulation_id != self.articulation.prepared_id:
                raise ValueError("Sparse articulated mass does not match articulation.")
            if self.articulation.nv == 0:
                return jnp.zeros((self.tendon_count,), dtype=q.dtype), mass.successful
            z_l = mass.solve_L(j_l.T[mass.topology.perm_array])
            r = jnp.sum(z_l * z_l, axis=0)
            return r, mass.successful & mass.is_current(q)
        if isinstance(mass, PreparedArticulatedMass):
            if mass.binding.articulation_id != self.articulation.prepared_id:
                raise ValueError("Prepared articulated mass does not match articulation.")
            res = mass.apply_inverse(
                self.articulation,
                q,
                j_l.T,
                rhs_axis=1,
                diagonal_augmentation=mass.binding.diagonal_augmentation,
            )
            r = jnp.sum(j_l * res.value.T, axis=-1)
            return r, res.successful
        raise TypeError(
            "mass must be PreparedSparseArticulatedMass or PreparedArticulatedMass."
        )

    def constraint_rows(
        self,
        configuration: ArrayLike,
        generalized_velocity: ArrayLike,
        step_size: ArrayLike,
        mass: TendonMassFactor,
        /,
        *,
        activation_margin: float = 0.0,
    ) -> TendonConstraintRows:
        """Assemble canonical spatial tendon spring and damped unilateral limit rows."""

        if (
            isinstance(activation_margin, bool)
            or not math.isfinite(float(activation_margin))
            or float(activation_margin) < 0.0
        ):
            raise ValueError("activation_margin must be finite and nonnegative.")
        q = self._configuration(configuration)
        v = self._velocity(generalized_velocity)
        dtype = q.dtype
        dt = jnp.asarray(step_size, dtype=dtype)
        if dt.shape != ():
            raise ValueError("step_size must be scalar.")
        pos, orient = self.articulation._poses(q)
        lengths, _, endpoint_inside = self._lengths_from_poses(pos, orient)
        j_l = self.length_jacobian(q)
        rates = contract("tn,n->t", j_l, v)
        r_k, mass_ok = self.effective_inverse_mass(q, mass, jacobian=j_l)
        route_mask = jnp.asarray(self.plan.route_plan.route_mask, dtype=jnp.bool_)
        geom_ok = mass_ok & ~jnp.any(endpoint_inside)
        return _assemble_tendon_constraint_rows(
            j_l,
            lengths,
            rates,
            r_k.astype(dtype),
            self.plan.rest_length,
            self.plan.lower_limit,
            self.plan.upper_limit,
            self.plan.stiffness,
            self.plan.damping,
            self.plan.limit_stiffness,
            self.plan.limit_damping,
            route_mask,
            dt,
            float(activation_margin),
            tensile_only=self.plan.tensile_only,
            geometry_ok=geom_ok,
        )


__all__ = [
    "FixedTendonPlan",
    "PreparedFixedTendon",
    "PreparedSpatialTendon",
    "SpatialTendonPlan",
    "TendonConstraintRows",
    "TendonWrapKind",
    "TendonWrapPlan",
]
