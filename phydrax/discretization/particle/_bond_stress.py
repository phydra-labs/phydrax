#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Quasi-static 6-DOF rigid bond stress-graph solver backed by ``phydrax.linalg``."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._admissibility import domain_guard, safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DualTransposeLinearOperator,
    FailurePolicy,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolveStatus,
    LinearSystem,
    LSMR,
    MINRES,
    OperatorCapabilities,
    OperatorProperties,
    PCG,
    solve as linalg_solve,
    TolerancePolicy,
)
from ...typing import checked, parse
from ._bond import (
    _normalize_quaternion,
    _quaternion_conjugate,
    _quaternion_increment,
    _quaternion_log,
    _quaternion_multiply,
    DEMBondState,
    FixedBondGraphPlan,
    PreparedFixedBondGraph,
)
from ._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
)


type BondStressLinearSolver = Literal["lsmr", "cg"]


def equivalent_sphere_diameter(volume: ArrayLike, /) -> Array:
    """Compute equivalent sphere diameter ``d = 2 * (3 V / (4 pi))^(1/3)``."""
    vol = jnp.asarray(volume)
    if not jnp.issubdtype(vol.dtype, jnp.floating):
        vol = vol.astype(jnp.float64)
    dtype = vol.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    positive = jnp.isfinite(vol) & (vol > zero)
    safe_vol = domain_guard(positive, vol, one)
    factor = jnp.asarray(3.0 / (4.0 * math.pi), dtype=dtype)
    exponent = jnp.asarray(1.0 / 3.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    return jnp.where(positive, two * jnp.power(safe_vol * factor, exponent), zero)


def _validate_positive_finite(value: float, name: str, /) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return result


def _validate_elastic_fatal(
    elastic: float, fatal: float, mode: str, /
) -> tuple[float, float]:
    elastic_ = _validate_positive_finite(elastic, f"{mode}_elastic_limit")
    fatal_ = _validate_positive_finite(fatal, f"{mode}_fatal_limit")
    if fatal_ <= elastic_:
        raise ValueError(
            f"{mode}_fatal_limit ({fatal_}) must exceed {mode}_elastic_limit ({elastic_})."
        )
    return elastic_, fatal_


@final
class BondStressMaterialPlan(StrictModule, NonTrainableState):
    """Elastic and fatal stress thresholds (Pa) for 6-DOF rigid bond fracture."""

    compression_elastic_limit: float = eqx.field(static=True)
    compression_fatal_limit: float = eqx.field(static=True)
    tension_elastic_limit: float = eqx.field(static=True)
    tension_fatal_limit: float = eqx.field(static=True)
    shear_elastic_limit: float = eqx.field(static=True)
    shear_fatal_limit: float = eqx.field(static=True)
    lever_arm_diameter: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        compression_elastic_limit: float,
        compression_fatal_limit: float,
        *,
        tension_elastic_limit: float | None = None,
        tension_fatal_limit: float | None = None,
        shear_elastic_limit: float | None = None,
        shear_fatal_limit: float | None = None,
        lever_arm_diameter: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        comp_el, comp_fat = _validate_elastic_fatal(
            compression_elastic_limit, compression_fatal_limit, "compression"
        )
        tens_el, tens_fat = _validate_elastic_fatal(
            comp_el if tension_elastic_limit is None else tension_elastic_limit,
            comp_fat if tension_fatal_limit is None else tension_fatal_limit,
            "tension",
        )
        shear_el, shear_fat = _validate_elastic_fatal(
            comp_el if shear_elastic_limit is None else shear_elastic_limit,
            comp_fat if shear_fatal_limit is None else shear_fatal_limit,
            "shear",
        )
        diameter = (
            None
            if lever_arm_diameter is None
            else _validate_positive_finite(lever_arm_diameter, "lever_arm_diameter")
        )
        generated = canonical_fingerprint(
            {
                "kind": "bond-stress-material-plan",
                "compression": [comp_el, comp_fat],
                "tension": [tens_el, tens_fat],
                "shear": [shear_el, shear_fat],
                "lever_arm_diameter": diameter,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.compression_elastic_limit = comp_el
        self.compression_fatal_limit = comp_fat
        self.tension_elastic_limit = tens_el
        self.tension_fatal_limit = tens_fat
        self.shear_elastic_limit = shear_el
        self.shear_fatal_limit = shear_fat
        self.lever_arm_diameter = diameter
        self.plan_id = identifier


@final
class BondStressSolverPolicy(StrictModule, NonTrainableState):
    """Numerical policy governing the quasi-static bond equilibrium solve."""

    tolerance: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    nondimensionalize: bool = eqx.field(static=True)
    equalize_masses: bool = eqx.field(static=True)
    graph_coarsening_levels: int = eqx.field(static=True)
    use_warm_start: bool = eqx.field(static=True)
    center_bonds: bool = eqx.field(static=True)
    linear_solver: BondStressLinearSolver = eqx.field(static=True)
    cg_damping: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        tolerance: float = 1.0e-4,
        max_iterations: int = 128,
        nondimensionalize: bool = True,
        equalize_masses: bool = False,
        graph_coarsening_levels: int = 0,
        use_warm_start: bool = True,
        center_bonds: bool = False,
        linear_solver: BondStressLinearSolver = "lsmr",
        cg_damping: float = 0.0,
        policy_id: str | None = None,
    ) -> None:
        tol = _validate_positive_finite(tolerance, "tolerance")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
            raise TypeError("max_iterations must be a positive integer.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if isinstance(graph_coarsening_levels, bool) or not isinstance(
            graph_coarsening_levels, int
        ):
            raise TypeError("graph_coarsening_levels must be a nonnegative integer.")
        if graph_coarsening_levels < 0:
            raise ValueError("graph_coarsening_levels must be nonnegative.")
        for flag_name, flag in (
            ("nondimensionalize", nondimensionalize),
            ("equalize_masses", equalize_masses),
            ("use_warm_start", use_warm_start),
            ("center_bonds", center_bonds),
        ):
            if not isinstance(flag, bool):
                raise TypeError(f"{flag_name} must be a bool.")
        solver = parse(linear_solver, BondStressLinearSolver, "linear_solver")
        if isinstance(cg_damping, bool):
            raise TypeError("cg_damping must be a nonnegative finite float.")
        damping = float(cg_damping)
        if not math.isfinite(damping) or damping < 0.0:
            raise ValueError("cg_damping must be finite and nonnegative.")
        generated = canonical_fingerprint(
            {
                "kind": "bond-stress-solver-policy",
                "tolerance": tol,
                "max_iterations": max_iterations,
                "nondimensionalize": nondimensionalize,
                "equalize_masses": equalize_masses,
                "graph_coarsening_levels": graph_coarsening_levels,
                "use_warm_start": use_warm_start,
                "center_bonds": center_bonds,
                "linear_solver": solver,
                "cg_damping": damping,
            }
        )
        identifier = generated if policy_id is None else str(policy_id)
        if not identifier:
            raise ValueError("policy_id must be nonempty.")
        self.tolerance = tol
        self.max_iterations = max_iterations
        self.nondimensionalize = nondimensionalize
        self.equalize_masses = equalize_masses
        self.graph_coarsening_levels = graph_coarsening_levels
        self.use_warm_start = use_warm_start
        self.center_bonds = center_bonds
        self.linear_solver = solver
        self.cg_damping = damping
        self.policy_id = identifier


@final
class BondEquilibriumOperator(AbstractLinearOperator):
    """Matrix-free nondimensionalized equilibrium map ``B = I^{-1/2} C``.

    Maps dimensionless bond impulses ``(bonds, 6)`` (linear force/impulse in
    ``[:, :3]``, pure couple/angular impulse at bond centroid in ``[:, 3:]``)
    to inertia-scaled node twists ``(nodes, 6)`` (linear in ``[:, :3]``,
    angular in ``[:, 3:]``).
    """

    left_indices: Array
    right_indices: Array
    scaled_offset_left: Array
    scaled_offset_right: Array
    bond_active_mask: Array
    inv_sqrt_mass_scaled: Array
    inv_sqrt_inertia_scaled: Array
    mass_scale: Array
    length_scale: Array
    node_count: int = eqx.field(static=True)
    bond_count: int = eqx.field(static=True)

    def __init__(
        self,
        left_indices: Array,
        right_indices: Array,
        scaled_offset_left: Array,
        scaled_offset_right: Array,
        bond_active_mask: Array,
        inv_sqrt_mass_scaled: Array,
        inv_sqrt_inertia_scaled: Array,
        mass_scale: Array,
        length_scale: Array,
        /,
        *,
        operator_id: str | None = None,
    ) -> None:
        bond_count = left_indices.shape[0]
        node_count = inv_sqrt_mass_scaled.shape[0]
        dtype = scaled_offset_left.dtype
        if right_indices.shape != (bond_count,) or bond_active_mask.shape != (
            bond_count,
        ):
            raise ValueError("Bond operator index and mask arrays must match bond count.")
        if scaled_offset_left.shape != (bond_count, 3) or scaled_offset_right.shape != (
            bond_count,
            3,
        ):
            raise ValueError("Scaled bond offsets must have shape (bonds, 3).")
        if inv_sqrt_inertia_scaled.shape != (node_count, 3, 3):
            raise ValueError("inv_sqrt_inertia_scaled must have shape (nodes, 3, 3).")
        source = ArraySpace((bond_count, 6), dtype=dtype)
        target = ArraySpace((node_count, 6), dtype=dtype)
        self.source = source
        self.target = target
        self.properties = OperatorProperties()
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
        )
        self.batch_shape = ()
        self.operator_id = (
            canonical_fingerprint(
                {
                    "kind": "bond-equilibrium-operator",
                    "source": source.space_id,
                    "target": target.space_id,
                    "node_count": node_count,
                    "bond_count": bond_count,
                }
            )
            if operator_id is None
            else str(operator_id)
        )
        if not self.operator_id:
            raise ValueError("operator_id must be nonempty.")
        self.left_indices = left_indices
        self.right_indices = right_indices
        self.scaled_offset_left = scaled_offset_left
        self.scaled_offset_right = scaled_offset_right
        self.bond_active_mask = bond_active_mask
        self.inv_sqrt_mass_scaled = inv_sqrt_mass_scaled
        self.inv_sqrt_inertia_scaled = inv_sqrt_inertia_scaled
        self.mass_scale = mass_scale
        self.length_scale = length_scale
        self.node_count = node_count
        self.bond_count = bond_count

    def mv(self, vector: ArrayLike, /) -> Array:
        value = jnp.asarray(self.source.validate(vector))
        dtype = value.dtype
        zero = jnp.zeros((), dtype=dtype)
        active = self.bond_active_mask[:, None]
        force = jnp.where(active, value[:, :3], zero)
        torque = jnp.where(active, value[:, 3:], zero)

        node_force = jnp.zeros((self.node_count, 3), dtype=dtype)
        node_force = node_force.at[self.left_indices].add(force)
        node_force = node_force.at[self.right_indices].add(-force)

        left_moment = torque + jnp.cross(self.scaled_offset_left, force)
        right_moment = -torque - jnp.cross(self.scaled_offset_right, force)
        node_torque = jnp.zeros((self.node_count, 3), dtype=dtype)
        node_torque = node_torque.at[self.left_indices].add(left_moment)
        node_torque = node_torque.at[self.right_indices].add(right_moment)

        scaled_lin = self.inv_sqrt_mass_scaled[:, None] * node_force
        scaled_ang = contract("nij,nj->ni", self.inv_sqrt_inertia_scaled, node_torque)
        return jnp.concatenate((scaled_lin, scaled_ang), axis=-1)

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        value = jnp.asarray(self.target.validate(vector))
        dtype = value.dtype
        zero = jnp.zeros((), dtype=dtype)
        lin_twist = self.inv_sqrt_mass_scaled[:, None] * value[:, :3]
        ang_twist = contract("nij,nj->ni", self.inv_sqrt_inertia_scaled, value[:, 3:])

        v_left = lin_twist[self.left_indices] + jnp.cross(
            ang_twist[self.left_indices], self.scaled_offset_left
        )
        v_right = lin_twist[self.right_indices] + jnp.cross(
            ang_twist[self.right_indices], self.scaled_offset_right
        )
        rel_lin = v_left - v_right
        rel_ang = ang_twist[self.left_indices] - ang_twist[self.right_indices]
        combined = jnp.concatenate((rel_lin, rel_ang), axis=-1)
        return jnp.where(self.bond_active_mask[:, None], combined, zero)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return self.transpose_mv(vector)

    def dual_transpose(self) -> DualTransposeLinearOperator:
        """Return the exact algebraic dual transpose ``B^T``."""
        return DualTransposeLinearOperator(self)

    def _materialize(self) -> Array:
        dtype = self.scaled_offset_left.dtype
        total_cols = self.bond_count * 6

        def column(index: Array) -> Array:
            unit = jax.nn.one_hot(index, total_cols, dtype=dtype).reshape(
                (self.bond_count, 6)
            )
            return self.mv(unit).reshape((-1,))

        columns = jax.lax.map(column, jnp.arange(total_cols, dtype=jnp.int32))
        return jnp.swapaxes(columns, -1, -2)


@final
class _BondNormalEquationOperator(AbstractLinearOperator):
    """Symmetric normal operator ``B^T B + d^2 I`` (SPD for ``d > 0``, PSD for ``d == 0``)."""

    equilibrium: BondEquilibriumOperator
    damping_squared: Array

    @checked
    def __init__(
        self,
        equilibrium: BondEquilibriumOperator,
        damping: float,
        /,
    ) -> None:
        space = equilibrium.source
        dtype = equilibrium.scaled_offset_left.dtype
        self.source = space
        self.target = space
        is_spd = damping > 0.0
        self.properties = (
            OperatorProperties(
                self_adjoint=True,
                positive_definite=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_definite": "construction",
                    "positive_semidefinite": "construction",
                },
            )
            if is_spd
            else OperatorProperties(
                self_adjoint=True,
                positive_definite=False,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_semidefinite": "construction",
                },
            )
        )
        self.capabilities = OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
        )
        self.batch_shape = ()
        self.operator_id = canonical_fingerprint(
            {
                "kind": "bond-normal-equation-operator",
                "equilibrium": equilibrium.operator_id,
                "damping": float(damping),
            }
        )
        self.equilibrium = equilibrium
        self.damping_squared = jnp.asarray(damping * damping, dtype=dtype)

    def mv(self, vector: ArrayLike, /) -> Array:
        value = jnp.asarray(self.source.validate(vector))
        active = self.equilibrium.bond_active_mask[:, None]
        normal = self.equilibrium.transpose_mv(self.equilibrium.mv(value))
        damped = normal + self.damping_squared * value
        # Inactive bonds receive unit gauge diagonal so inactive DOFs stay well-conditioned.
        return jnp.where(active, damped, value)

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        return self.mv(vector)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return self.mv(vector)

    def _materialize(self) -> Array:
        mat = self.equilibrium._materialize()
        gram = mat.T @ mat
        dtype = gram.dtype
        active = jnp.repeat(self.equilibrium.bond_active_mask, 6)
        eye = jnp.eye(gram.shape[0], dtype=dtype)
        active_2d = active[:, None] & active[None, :]
        damped = gram + self.damping_squared * eye
        return jnp.where(active_2d, damped, eye)


def _symmetric_spd_sqrt_and_inv_sqrt(
    inertia_host: np.ndarray, mobile_host: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Host exact eigendecomposition of symmetric 3x3 COM inertia tensors."""
    count = inertia_host.shape[0]
    sqrt_out = np.zeros((count, 3, 3), dtype=np.float64)
    inv_sqrt_out = np.zeros((count, 3, 3), dtype=np.float64)
    for index in range(count):
        if not mobile_host[index]:
            continue
        tensor = 0.5 * (inertia_host[index] + inertia_host[index].T)
        eigvals, eigvecs = np.linalg.eigh(tensor)
        if np.any(eigvals <= 0.0) or not np.all(np.isfinite(eigvals)):
            raise ValueError("Mobile rigid-body inertia tensors must be SPD.")
        sqrt_vals = np.sqrt(eigvals)
        inv_sqrt_vals = 1.0 / sqrt_vals
        sqrt_out[index] = (eigvecs * sqrt_vals[None, :]) @ eigvecs.T
        inv_sqrt_out[index] = (eigvecs * inv_sqrt_vals[None, :]) @ eigvecs.T
    return sqrt_out, inv_sqrt_out


def _infer_node_volumes_from_inertia(
    masses: np.ndarray, inertia_com: np.ndarray, active: np.ndarray, /
) -> np.ndarray:
    """Infer equivalent sphere volume from ``I = (2/5) m R^2`` when omitted."""
    trace = np.trace(inertia_com, axis1=-2, axis2=-1) / 3.0
    safe_mass = np.where(active & (masses > 0.0), masses, 1.0)
    radius_sq = np.maximum(2.5 * trace / safe_mass, 1.0e-18)
    radius = np.sqrt(radius_sq)
    volumes = (4.0 / 3.0) * math.pi * radius**3
    return np.where(active, volumes, 0.0)


def _compute_graph_coarsening(
    node_count: int,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    static_mask: np.ndarray,
    levels: int,
    /,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Deterministic greedy multi-level node coarsening preserving static status."""
    bond_count = left_indices.shape[0]
    if levels == 0 or node_count == 0 or bond_count == 0:
        return (
            np.arange(node_count, dtype=np.int32),
            node_count,
            left_indices.astype(np.int32, copy=True),
            right_indices.astype(np.int32, copy=True),
            np.arange(bond_count, dtype=np.int32),
            bond_count,
        )
    group = np.arange(node_count, dtype=np.int32)
    group_size = np.ones((node_count,), dtype=np.int32)
    for level in range(levels):
        max_size = 1 << (level + 1)
        for bond_idx in range(bond_count):
            u = int(left_indices[bond_idx])
            v = int(right_indices[bond_idx])
            if bool(static_mask[u]) != bool(static_mask[v]):
                continue
            gu = int(group[u])
            gv = int(group[v])
            if gu == gv:
                continue
            if int(group_size[gu]) + int(group_size[gv]) > max_size:
                continue
            keep, drop = (gu, gv) if gu < gv else (gv, gu)
            members = group == drop
            group[members] = keep
            group_size[keep] += group_size[drop]
            group_size[drop] = 0
    unique_groups = np.unique(group)
    remap = np.empty((node_count,), dtype=np.int32)
    for coarse_idx, grp in enumerate(unique_groups):
        remap[group == grp] = coarse_idx
    coarse_node_count = unique_groups.size
    pair_to_coarse: dict[tuple[int, int], int] = {}
    coarse_left: list[int] = []
    coarse_right: list[int] = []
    fine_to_coarse = np.full((bond_count,), -1, dtype=np.int32)
    for bond_idx in range(bond_count):
        cu = int(remap[int(left_indices[bond_idx])])
        cv = int(remap[int(right_indices[bond_idx])])
        if cu == cv:
            continue
        key = (cu, cv) if cu < cv else (cv, cu)
        if key not in pair_to_coarse:
            pair_to_coarse[key] = len(coarse_left)
            coarse_left.append(key[0])
            coarse_right.append(key[1])
        fine_to_coarse[bond_idx] = pair_to_coarse[key]
    return (
        remap,
        coarse_node_count,
        np.asarray(coarse_left, dtype=np.int32),
        np.asarray(coarse_right, dtype=np.int32),
        fine_to_coarse,
        len(coarse_left),
    )


@final
class BondStressGraphPlan(StrictModule, NonTrainableState):
    """Declarative plan binding a fixed bond graph, material limits, and solver policy."""

    bonds: FixedBondGraphPlan
    material: BondStressMaterialPlan
    policy: BondStressSolverPolicy
    static_mask: Array | None
    node_volumes: Array | None
    bond_fracture_energy: Array | None
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        bonds: FixedBondGraphPlan,
        material: BondStressMaterialPlan,
        /,
        *,
        policy: BondStressSolverPolicy | None = None,
        static_mask: ArrayLike | None = None,
        node_volumes: ArrayLike | None = None,
        bond_fracture_energy: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        if bonds.anchor_left.shape[1] != 3:
            raise ValueError("BondStressGraphPlan requires 3-D (6-DOF) rigid bonds.")
        policy_ = BondStressSolverPolicy() if policy is None else policy
        if not isinstance(policy_, BondStressSolverPolicy):
            raise TypeError("policy must be a BondStressSolverPolicy or None.")
        static_host = (
            None if static_mask is None else np.asarray(static_mask, dtype=np.bool_)
        )
        if static_host is not None and static_host.ndim != 1:
            raise ValueError("static_mask must be a rank-1 boolean array.")
        vol_host = (
            None if node_volumes is None else np.asarray(node_volumes, dtype=np.float64)
        )
        if vol_host is not None and (
            vol_host.ndim != 1 or np.any(~np.isfinite(vol_host)) or np.any(vol_host < 0.0)
        ):
            raise ValueError("node_volumes must be a finite nonnegative rank-1 array.")
        energy_host = (
            None
            if bond_fracture_energy is None
            else np.broadcast_to(
                np.asarray(bond_fracture_energy, dtype=np.float64),
                (bonds.bond_ids.shape[0],),
            ).copy()
        )
        if energy_host is not None and (
            np.any(~np.isfinite(energy_host)) or np.any(energy_host < 0.0)
        ):
            raise ValueError("bond_fracture_energy must be finite and nonnegative.")
        payload: dict[str, object] = {
            "kind": "bond-stress-graph-plan",
            "bonds": bonds.plan_id,
            "material": material.plan_id,
            "policy": policy_.policy_id,
        }
        if static_host is not None:
            payload["static_mask"] = array_tree_fingerprint(static_host)
        if vol_host is not None:
            payload["node_volumes"] = array_tree_fingerprint(vol_host)
        if energy_host is not None:
            payload["bond_fracture_energy"] = array_tree_fingerprint(energy_host)
        generated = canonical_fingerprint(payload)
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.bonds = bonds
        self.material = material
        self.policy = policy_
        self.static_mask = (
            None if static_host is None else jnp.asarray(static_host, dtype=jnp.bool_)
        )
        self.node_volumes = (
            None if vol_host is None else jnp.asarray(vol_host, dtype=jnp.float64)
        )
        self.bond_fracture_energy = (
            None if energy_host is None else jnp.asarray(energy_host, dtype=jnp.float64)
        )
        self.plan_id = identifier

    def prepare(
        self,
        target: PreparedRigidBodySet | PreparedFixedBondGraph,
        /,
    ) -> PreparedBondStressGraph:
        if isinstance(target, PreparedFixedBondGraph):
            if target.plan.plan_id != self.bonds.plan_id:
                raise ValueError(
                    "PreparedFixedBondGraph does not match BondStressGraphPlan.bonds."
                )
            prepared_bonds = target
        elif isinstance(target, PreparedRigidBodySet):
            prepared_bonds = self.bonds.prepare(target)
        else:
            raise TypeError(
                "prepare expects a PreparedRigidBodySet or PreparedFixedBondGraph."
            )
        return PreparedBondStressGraph(self, prepared_bonds)


@final
class PreparedBondStressGraph(StrictModule, NonTrainableState):
    """Prepared quasi-static 6-DOF stress-graph owner bound to rigid bodies and bonds."""

    plan: BondStressGraphPlan
    bonds: PreparedFixedBondGraph
    bodies: PreparedRigidBodySet
    material: BondStressMaterialPlan
    policy: BondStressSolverPolicy
    static_mask: Array
    mobile_mask: Array
    node_volumes: Array
    node_diameters: Array
    bond_lever_diameters: Array
    bond_fracture_energy: Array
    sqrt_inertia_com: Array
    inv_sqrt_inertia_com: Array
    coarse_node_indices: Array
    coarse_bond_left: Array
    coarse_bond_right: Array
    fine_to_coarse_bond: Array
    coarse_node_count: int = eqx.field(static=True)
    coarse_bond_count: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: BondStressGraphPlan,
        bonds: PreparedFixedBondGraph,
        /,
    ) -> None:
        if bonds.plan.plan_id != plan.bonds.plan_id:
            raise ValueError("Prepared bond graph does not match plan.bonds.")
        bodies = bonds.bodies
        if bodies.ambient_dimension != 3:
            raise ValueError("PreparedBondStressGraph requires 3-D rigid bodies.")
        node_count = bodies.capacity
        bond_count = bonds.capacity
        dtype = bodies.particles.safe_masses.dtype
        active_host = np.asarray(bodies.particles.active_mask, dtype=np.bool_)
        fixed_host = np.asarray(bodies.fixed_mask, dtype=np.bool_)
        if plan.static_mask is not None:
            plan_static = np.asarray(plan.static_mask, dtype=np.bool_)
            if plan_static.shape != (node_count,):
                raise ValueError("static_mask must match rigid-body capacity.")
            fixed_host = fixed_host | plan_static
        static_host = fixed_host | ~active_host
        mobile_host = active_host & ~static_host

        masses_host = np.asarray(bodies.particles.safe_masses, dtype=np.float64)
        inertia_host = np.asarray(bodies.inertia_com, dtype=np.float64)
        sqrt_inertia_host, inv_sqrt_inertia_host = _symmetric_spd_sqrt_and_inv_sqrt(
            inertia_host, mobile_host
        )

        if plan.node_volumes is not None:
            volumes_host = np.asarray(plan.node_volumes, dtype=np.float64)
            if volumes_host.shape != (node_count,):
                raise ValueError("node_volumes must match rigid-body capacity.")
            if np.any(mobile_host & (volumes_host <= 0.0)):
                raise ValueError("Mobile nodes must have strictly positive volume.")
        else:
            volumes_host = _infer_node_volumes_from_inertia(
                masses_host, inertia_host, active_host
            )

        if plan.material.lever_arm_diameter is not None:
            node_diameters_host = np.full(
                (node_count,), plan.material.lever_arm_diameter, dtype=np.float64
            )
        else:
            node_diameters_host = np.asarray(
                equivalent_sphere_diameter(volumes_host), dtype=np.float64
            )

        left_host = np.asarray(bonds.left_indices, dtype=np.int32)
        right_host = np.asarray(bonds.right_indices, dtype=np.int32)
        rest_len_host = np.asarray(bonds.rest_length, dtype=np.float64)
        bond_diam_host = np.empty((bond_count,), dtype=np.float64)
        for index in range(bond_count):
            if plan.material.lever_arm_diameter is not None:
                bond_diam_host[index] = plan.material.lever_arm_diameter
                continue
            li = int(left_host[index])
            ri = int(right_host[index])
            dl = float(node_diameters_host[li])
            dr = float(node_diameters_host[ri])
            if dl > 0.0 and dr > 0.0:
                bond_diam_host[index] = 0.5 * (dl + dr)
            elif dl > 0.0:
                bond_diam_host[index] = dl
            elif dr > 0.0:
                bond_diam_host[index] = dr
            else:
                bond_diam_host[index] = max(float(rest_len_host[index]), 1.0e-6)

        if plan.bond_fracture_energy is None:
            energy_host = np.ones((bond_count,), dtype=np.float64)
        else:
            energy_host = np.asarray(plan.bond_fracture_energy, dtype=np.float64)

        (
            coarse_nodes,
            coarse_node_count,
            coarse_left,
            coarse_right,
            fine_to_coarse,
            coarse_bond_count,
        ) = _compute_graph_coarsening(
            node_count,
            left_host,
            right_host,
            static_host,
            plan.policy.graph_coarsening_levels,
        )

        self.plan = plan
        self.bonds = bonds
        self.bodies = bodies
        self.material = plan.material
        self.policy = plan.policy
        self.static_mask = jnp.asarray(static_host, dtype=jnp.bool_)
        self.mobile_mask = jnp.asarray(mobile_host, dtype=jnp.bool_)
        self.node_volumes = jnp.asarray(volumes_host, dtype=dtype)
        self.node_diameters = jnp.asarray(node_diameters_host, dtype=dtype)
        self.bond_lever_diameters = jnp.asarray(bond_diam_host, dtype=dtype)
        self.bond_fracture_energy = jnp.asarray(energy_host, dtype=dtype)
        self.sqrt_inertia_com = jnp.asarray(sqrt_inertia_host, dtype=dtype)
        self.inv_sqrt_inertia_com = jnp.asarray(inv_sqrt_inertia_host, dtype=dtype)
        self.coarse_node_indices = jnp.asarray(coarse_nodes, dtype=jnp.int32)
        self.coarse_bond_left = jnp.asarray(coarse_left, dtype=jnp.int32)
        self.coarse_bond_right = jnp.asarray(coarse_right, dtype=jnp.int32)
        self.fine_to_coarse_bond = jnp.asarray(fine_to_coarse, dtype=jnp.int32)
        self.coarse_node_count = coarse_node_count
        self.coarse_bond_count = coarse_bond_count
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-bond-stress-graph",
                "plan": plan.plan_id,
                "bonds": bonds.prepared_id,
            }
        )

    def build_operator(
        self,
        kinematics: RigidBodyKinematics,
        /,
        *,
        bond_intact_mask: ArrayLike | None = None,
    ) -> BondEquilibriumOperator:
        """Build the matrix-free ``B = I^{-1/2} C`` operator for the given pose."""
        intact = (
            jnp.ones((self.bonds.capacity,), dtype=jnp.bool_)
            if bond_intact_mask is None
            else jnp.asarray(bond_intact_mask, dtype=jnp.bool_)
        )
        if intact.shape != (self.bonds.capacity,):
            raise ValueError("bond_intact_mask must have bond-capacity shape.")
        operator, _, _, _, _ = _assemble_fine_operator_and_geometry(
            self, kinematics, intact
        )
        return operator

    def solve(
        self,
        kinematics: RigidBodyKinematics,
        /,
        *,
        bond_state: DEMBondState | None = None,
        external_force: ArrayLike | None = None,
        external_torque: ArrayLike | None = None,
        external_acceleration: ArrayLike | None = None,
        external_angular_acceleration: ArrayLike | None = None,
        gravity: ArrayLike | None = None,
        centrifugal_angular_velocity: ArrayLike | None = None,
        centrifugal_pivot: ArrayLike | None = None,
        warm_start_impulses: ArrayLike | None = None,
        step_index: ArrayLike = 0,
    ) -> BondStressResult:
        """Solve quasi-static bond stresses, damage increments, and excess wrenches."""
        return solve_bond_stress(
            self,
            kinematics,
            bond_state=bond_state,
            external_force=external_force,
            external_torque=external_torque,
            external_acceleration=external_acceleration,
            external_angular_acceleration=external_angular_acceleration,
            gravity=gravity,
            centrifugal_angular_velocity=centrifugal_angular_velocity,
            centrifugal_pivot=centrifugal_pivot,
            warm_start_impulses=warm_start_impulses,
            step_index=step_index,
        )


@final
class BondStressResult(StrictModule):
    """Solved 6-DOF bond impulses, stress decomposition, damage, and excess wrenches."""

    bond_force: Array
    bond_torque: Array
    normal_stress: Array
    shear_stress: Array
    compression_stress: Array
    tension_stress: Array
    axial_stress: Array
    bending_stress: Array
    twisting_stress: Array
    damage_increment: Array
    overstressed_mask: Array
    newly_broken_mask: Array
    bond_state: DEMBondState
    excess_body_force: Array
    excess_body_torque: Array
    linear_residual: Array
    angular_residual: Array
    solve_status: Array
    iterations: Array
    converged: Array
    successful: Array


def bond_stress_centrifugal_acceleration(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    angular_velocity: ArrayLike,
    /,
    *,
    pivot: ArrayLike | None = None,
) -> Array:
    """Outward centrifugal acceleration ``-omega x (omega x (x - x_pivot))``."""
    dtype = kinematics.position.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    omega = jnp.asarray(angular_velocity, dtype=dtype)
    if omega.shape != (3,):
        raise ValueError("angular_velocity must have shape (3,).")
    if pivot is None:
        masses = jnp.where(
            prepared.mobile_mask,
            prepared.bodies.particles.safe_masses.astype(dtype),
            zero,
        )
        total_mass = jnp.sum(masses)
        has_mobile = total_mass > zero
        safe_total = domain_guard(has_mobile, total_mass, one)
        center = jnp.where(
            has_mobile,
            jnp.sum(masses[:, None] * kinematics.position, axis=0) / safe_total,
            jnp.zeros((3,), dtype=dtype),
        )
    else:
        center = jnp.asarray(pivot, dtype=dtype)
        if center.shape != (3,):
            raise ValueError("pivot must have shape (3,).")
    rel = kinematics.position - center[None, :]
    omega_b = jnp.broadcast_to(omega[None, :], rel.shape)
    centripetal = jnp.cross(omega_b, jnp.cross(omega_b, rel))
    # Outward inertial centrifugal acceleration puts rotating bonds into tension.
    return jnp.where(prepared.mobile_mask[:, None], -centripetal, zero)


def _bond_world_geometry(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Compute world bond centroids, lever offsets ``(r_left, r_right)``, and unit normals."""
    dtype = kinematics.position.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    left = prepared.bonds.left_indices
    right = prepared.bonds.right_indices

    rotation = quaternion_rotation_matrix(kinematics.orientation)
    rot_left = rotation[left]
    rot_right = rotation[right]
    anchor_left = prepared.bonds.plan.anchor_left.astype(dtype)
    anchor_right = prepared.bonds.plan.anchor_right.astype(dtype)
    left_anchor_world = kinematics.position[left] + contract(
        "bij,bj->bi", rot_left, anchor_left
    )
    right_anchor_world = kinematics.position[right] + contract(
        "bij,bj->bi", rot_right, anchor_right
    )
    centroid = half * (left_anchor_world + right_anchor_world)

    pos_left = kinematics.position[left]
    pos_right = kinematics.position[right]

    if prepared.policy.center_bonds:
        both_mobile = prepared.mobile_mask[left] & prepared.mobile_mask[right]
        mid_offset = half * (pos_right - pos_left)
        r_left = jnp.where(both_mobile[:, None], mid_offset, centroid - pos_left)
        r_right = jnp.where(both_mobile[:, None], -mid_offset, centroid - pos_right)
    else:
        r_left = centroid - pos_left
        r_right = centroid - pos_right

    # Rotate rest bond direction using the midpoint SO(3) bond orientation.
    q_left = _normalize_quaternion(kinematics.orientation[left])
    q_right = _normalize_quaternion(kinematics.orientation[right])
    rest_rel = prepared.bonds.plan.rest_relative_orientation.astype(dtype)
    q_right_eff = _quaternion_multiply(q_right, _quaternion_conjugate(rest_rel))
    q_rel_body = _normalize_quaternion(
        _quaternion_multiply(_quaternion_conjugate(q_left), q_right_eff)
    )
    theta_body = _quaternion_log(q_rel_body)
    q_bond = _normalize_quaternion(
        _quaternion_multiply(q_left, _quaternion_increment(half * theta_body))
    )
    rot_bond = quaternion_rotation_matrix(q_bond)
    normal = contract("bij,bj->bi", rot_bond, prepared.bonds.rest_direction.astype(dtype))
    norm_val = safe_norm(normal, axis=-1)
    valid_norm = norm_val > zero
    safe_n = domain_guard(valid_norm, norm_val, one)
    normal = jnp.where(
        valid_norm[:, None],
        normal / safe_n[:, None],
        jnp.broadcast_to(
            jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)[None, :], normal.shape
        ),
    )
    com_delta = pos_right - pos_left
    alignment = jnp.sum(normal * com_delta, axis=-1)
    normal = jnp.where((alignment < zero)[:, None], -normal, normal)
    return centroid, r_left, r_right, normal


def _compute_scales(
    prepared: PreparedBondStressGraph,
    r_left: Array,
    r_right: Array,
    bond_active: Array,
    /,
) -> tuple[Array, Array]:
    """Compute characteristic mass scale (geometric mean) and length scale."""
    dtype = r_left.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    if not prepared.policy.nondimensionalize:
        return one, one

    left = prepared.bonds.left_indices
    right = prepared.bonds.right_indices
    left_active = bond_active & prepared.mobile_mask[left]
    right_active = bond_active & prepared.mobile_mask[right]
    len_left = jnp.where(left_active, safe_norm(r_left, axis=-1), zero)
    len_right = jnp.where(right_active, safe_norm(r_right, axis=-1), zero)
    offset_count = jnp.sum(left_active.astype(dtype)) + jnp.sum(
        right_active.astype(dtype)
    )
    has_offsets = offset_count > zero
    safe_offset_count = domain_guard(has_offsets, offset_count, one)
    mean_offset = (jnp.sum(len_left) + jnp.sum(len_right)) / safe_offset_count
    length_positive = has_offsets & (mean_offset > zero)
    length_scale = jnp.where(length_positive, mean_offset, one)

    masses = prepared.bodies.particles.safe_masses.astype(dtype)
    mobile = prepared.mobile_mask & (masses > zero)
    safe_masses = domain_guard(mobile, masses, one)
    log_sum = jnp.sum(jnp.where(mobile, jnp.log(safe_masses), zero))
    mobile_count = jnp.sum(mobile.astype(dtype))
    has_mobile = mobile_count > zero
    safe_mobile_count = domain_guard(has_mobile, mobile_count, one)
    mass_scale = jnp.where(has_mobile, jnp.exp(log_sum / safe_mobile_count), one)
    return mass_scale, length_scale


def _assemble_fine_operator_and_geometry(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    bond_intact: Array,
    /,
) -> tuple[BondEquilibriumOperator, Array, Array, Array, Array]:
    """Assemble ``B = I^{-1/2} C`` and return ``(operator, centroid, r_left, r_right, normal)``."""
    dtype = kinematics.position.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    left = prepared.bonds.left_indices
    right = prepared.bonds.right_indices

    centroid, r_left, r_right, normal = _bond_world_geometry(prepared, kinematics)
    bond_active = bond_intact & (prepared.mobile_mask[left] | prepared.mobile_mask[right])
    mass_scale, length_scale = _compute_scales(prepared, r_left, r_right, bond_active)

    rotation = quaternion_rotation_matrix(kinematics.orientation)
    inv_sqrt_I_world = contract(
        "nij,njk,nlk->nil",
        rotation,
        prepared.inv_sqrt_inertia_com.astype(dtype),
        rotation,
    )

    masses = prepared.bodies.particles.safe_masses.astype(dtype)
    mobile = prepared.mobile_mask
    eye3 = jnp.broadcast_to(
        jnp.eye(3, dtype=dtype)[None, :, :], (prepared.bodies.capacity, 3, 3)
    )
    if prepared.policy.equalize_masses:
        inv_sqrt_m_scaled = jnp.where(mobile, one, zero)
        inv_sqrt_I_scaled = jnp.where(mobile[:, None, None], eye3, zero)
    else:
        safe_m = domain_guard(mobile, masses, one)
        inv_sqrt_m_scaled = jnp.where(mobile, jnp.sqrt(mass_scale / safe_m), zero)
        inertia_scale_sqrt = jnp.sqrt(mass_scale) * length_scale
        inv_sqrt_I_scaled = jnp.where(
            mobile[:, None, None], inertia_scale_sqrt * inv_sqrt_I_world, zero
        )

    scaled_r_left = r_left / length_scale
    scaled_r_right = r_right / length_scale
    operator = BondEquilibriumOperator(
        left,
        right,
        scaled_r_left,
        scaled_r_right,
        bond_active,
        inv_sqrt_m_scaled,
        inv_sqrt_I_scaled,
        mass_scale,
        length_scale,
    )
    return operator, centroid, r_left, r_right, normal


def _assemble_external_wrench(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    *,
    external_force: ArrayLike | None,
    external_torque: ArrayLike | None,
    external_acceleration: ArrayLike | None,
    external_angular_acceleration: ArrayLike | None,
    gravity: ArrayLike | None,
    centrifugal_angular_velocity: ArrayLike | None,
    centrifugal_pivot: ArrayLike | None,
) -> tuple[Array, Array]:
    """Combine all external linear and angular load sources into physical nodal wrenches."""
    dtype = kinematics.position.dtype
    node_count = prepared.bodies.capacity
    zero = jnp.zeros((), dtype=dtype)
    mobile = prepared.mobile_mask[:, None]
    masses = jnp.where(
        prepared.mobile_mask,
        prepared.bodies.particles.safe_masses.astype(dtype),
        zero,
    )

    ext_force = jnp.zeros((node_count, 3), dtype=dtype)
    ext_torque = jnp.zeros((node_count, 3), dtype=dtype)

    if external_force is not None:
        force = jnp.asarray(external_force, dtype=dtype)
        if force.shape != (node_count, 3):
            raise ValueError("external_force must have shape (bodies, 3).")
        ext_force = ext_force + force

    if external_torque is not None:
        torque = jnp.asarray(external_torque, dtype=dtype)
        if torque.shape != (node_count, 3):
            raise ValueError("external_torque must have shape (bodies, 3).")
        ext_torque = ext_torque + torque

    if external_acceleration is not None:
        acc = jnp.asarray(external_acceleration, dtype=dtype)
        if acc.shape != (node_count, 3):
            raise ValueError("external_acceleration must have shape (bodies, 3).")
        ext_force = ext_force + masses[:, None] * acc

    if external_angular_acceleration is not None:
        alpha = jnp.asarray(external_angular_acceleration, dtype=dtype)
        if alpha.shape != (node_count, 3):
            raise ValueError("external_angular_acceleration must have shape (bodies, 3).")
        rotation = quaternion_rotation_matrix(kinematics.orientation)
        inertia_world = contract(
            "nij,njk,nlk->nil",
            rotation,
            prepared.bodies.inertia_com.astype(dtype),
            rotation,
        )
        ext_torque = ext_torque + contract("nij,nj->ni", inertia_world, alpha)

    if gravity is not None:
        grav = jnp.asarray(gravity, dtype=dtype)
        if grav.shape != (3,):
            raise ValueError("gravity must have shape (3,).")
        ext_force = ext_force + masses[:, None] * grav[None, :]

    if centrifugal_angular_velocity is not None:
        cent_acc = bond_stress_centrifugal_acceleration(
            prepared,
            kinematics,
            centrifugal_angular_velocity,
            pivot=centrifugal_pivot,
        )
        ext_force = ext_force + masses[:, None] * cent_acc

    return jnp.where(mobile, ext_force, zero), jnp.where(mobile, ext_torque, zero)


def _assemble_operator_rhs(
    operator: BondEquilibriumOperator,
    ext_force: Array,
    ext_torque: Array,
    /,
) -> Array:
    """Assemble dimensionless equilibrium RHS ``-I^{-1/2} W_ext`` matching ``operator``."""
    lin_scale = operator.mass_scale * operator.length_scale
    ang_scale = lin_scale * operator.length_scale
    rhs_lin = -operator.inv_sqrt_mass_scaled[:, None] * (ext_force / lin_scale)
    rhs_ang = -contract(
        "nij,nj->ni",
        operator.inv_sqrt_inertia_scaled,
        ext_torque / ang_scale,
    )
    return jnp.concatenate((rhs_lin, rhs_ang), axis=-1)


def _solve_operator_system(
    operator: BondEquilibriumOperator,
    rhs: Array,
    policy: BondStressSolverPolicy,
    initial_guess: Array | None,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Dispatch the matrix-free stress solve through ``phydrax.linalg``."""
    dtype = rhs.dtype
    zero = jnp.zeros((), dtype=dtype)
    abs_tol = float(max(1.0e-12, 10.0 * float(jnp.finfo(dtype).eps)))
    tolerance = TolerancePolicy(
        relative=policy.tolerance,
        absolute=abs_tol,
        max_steps=policy.max_iterations,
    )
    failure = FailurePolicy("status")
    guess = (
        None
        if initial_guess is None
        else jnp.where(operator.bond_active_mask[:, None], initial_guess, zero)
    )

    match policy.linear_solver:
        case "lsmr":
            problem = LeastSquaresProblem(operator)
            solve_policy = LinearSolvePolicy(
                LSMR(),
                tolerance=tolerance,
                failure=failure,
            )
            result = linalg_solve(problem, rhs, policy=solve_policy, initial_guess=guess)
        case "cg":
            normal_op = _BondNormalEquationOperator(operator, policy.cg_damping)
            normal_rhs = operator.transpose_mv(rhs)
            problem = LinearSystem(normal_op)
            method = PCG() if policy.cg_damping > 0.0 else MINRES()
            solve_policy = LinearSolvePolicy(
                method,
                tolerance=tolerance,
                failure=failure,
            )
            result = linalg_solve(
                problem, normal_rhs, policy=solve_policy, initial_guess=guess
            )
        case _:
            assert_never(policy.linear_solver)

    solution = jnp.where(operator.bond_active_mask[:, None], result.value, zero)
    normal_res = operator.transpose_mv(rhs - operator.mv(solution))
    lin_res = safe_norm(normal_res[:, :3].reshape((-1,)))
    ang_res = safe_norm(normal_res[:, 3:].reshape((-1,)))
    return (
        solution,
        lin_res,
        ang_res,
        result.status,
        result.diagnostics.iterations,
    )


def _symmetric_spd_inv_sqrt_jax(
    inertia_world: Array,
    mobile_mask: Array,
    /,
) -> Array:
    """Pure-JAX exact symmetric ``I^{-1/2}`` for batched 3x3 world inertia tensors."""
    dtype = inertia_world.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    sym_I = half * (inertia_world + jnp.swapaxes(inertia_world, -1, -2))
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype)[None, :, :], inertia_world.shape)
    safe_I = jnp.where(mobile_mask[:, None, None], sym_I, eye3)
    eigvals, eigvecs = jnp.linalg.eigh(safe_I)
    valid = mobile_mask[:, None] & (eigvals > zero)
    safe_vals = domain_guard(valid, eigvals, one)
    inv_sqrt_vals = jnp.where(valid, jnp.reciprocal(jnp.sqrt(safe_vals)), zero)
    return contract("nij,nj,nkj->nik", eigvecs, inv_sqrt_vals, eigvecs)


def _compute_coarse_scales(
    nondimensionalize: bool,
    coarse_mobile: Array,
    safe_cm: Array,
    c_left: Array,
    c_right: Array,
    c_r_left: Array,
    c_r_right: Array,
    c_bond_active: Array,
    /,
) -> tuple[Array, Array]:
    """Compute characteristic mass and length scales for the coarsened equilibrium map."""
    dtype = safe_cm.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    if not nondimensionalize:
        return one, one
    has_mobile = jnp.any(coarse_mobile)
    mobile_cnt = domain_guard(has_mobile, jnp.sum(coarse_mobile.astype(dtype)), one)
    mass_scale = jnp.where(
        has_mobile,
        jnp.exp(jnp.sum(jnp.where(coarse_mobile, jnp.log(safe_cm), zero)) / mobile_cnt),
        one,
    )
    left_m = c_bond_active & coarse_mobile[c_left]
    right_m = c_bond_active & coarse_mobile[c_right]
    length_sum = jnp.sum(jnp.where(left_m, safe_norm(c_r_left, axis=-1), zero)) + jnp.sum(
        jnp.where(right_m, safe_norm(c_r_right, axis=-1), zero)
    )
    offset_cnt = jnp.sum(left_m.astype(dtype)) + jnp.sum(right_m.astype(dtype))
    has_len = (offset_cnt > zero) & (length_sum > zero)
    length_scale = jnp.where(
        has_len,
        length_sum / domain_guard(offset_cnt > zero, offset_cnt, one),
        one,
    )
    return mass_scale, length_scale


def _aggregate_coarse_supernodes(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    ext_force: Array,
    ext_torque: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Aggregate super-node mass, COM, exact Steiner inertia, and parallel-axis wrench."""
    dtype = kinematics.position.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    node_count = prepared.bodies.capacity
    coarse_nodes = prepared.coarse_node_count
    node_map = prepared.coarse_node_indices

    fine_masses = jnp.where(
        prepared.mobile_mask,
        prepared.bodies.particles.safe_masses.astype(dtype),
        zero,
    )
    coarse_mass = jnp.zeros((coarse_nodes,), dtype=dtype).at[node_map].add(fine_masses)
    coarse_mobile = jnp.zeros((coarse_nodes,), dtype=jnp.int32).at[node_map].max(
        prepared.mobile_mask.astype(jnp.int32)
    ) > jnp.asarray(0, dtype=jnp.int32)
    safe_cm = domain_guard(coarse_mobile, coarse_mass, one)
    mobile_pos = (
        jnp.zeros((coarse_nodes, 3), dtype=dtype)
        .at[node_map]
        .add(fine_masses[:, None] * kinematics.position)
        / safe_cm[:, None]
    )
    cluster_counts = (
        jnp.zeros((coarse_nodes,), dtype=dtype)
        .at[node_map]
        .add(jnp.ones((node_count,), dtype=dtype))
    )
    safe_cnt = domain_guard(cluster_counts > zero, cluster_counts, one)
    static_pos = (
        jnp.zeros((coarse_nodes, 3), dtype=dtype).at[node_map].add(kinematics.position)
        / safe_cnt[:, None]
    )
    coarse_pos = jnp.where(coarse_mobile[:, None], mobile_pos, static_pos)

    # Exact Steiner parallel-axis super-node inertia and parallel-axis external torque.
    rotation = quaternion_rotation_matrix(kinematics.orientation)
    fine_I_world = contract(
        "nij,njk,nlk->nil",
        rotation,
        prepared.bodies.inertia_com.astype(dtype),
        rotation,
    )
    rel_pos = kinematics.position - coarse_pos[node_map]
    r_sq = jnp.sum(rel_pos * rel_pos, axis=-1)
    outer = rel_pos[:, :, None] * rel_pos[:, None, :]
    eye3_1 = jnp.eye(3, dtype=dtype)[None, :, :]
    steiner = fine_I_world + fine_masses[:, None, None] * (
        r_sq[:, None, None] * eye3_1 - outer
    )
    coarse_I_world = (
        jnp.zeros((coarse_nodes, 3, 3), dtype=dtype)
        .at[node_map]
        .add(jnp.where(prepared.mobile_mask[:, None, None], steiner, zero))
    )
    coarse_ext_force = (
        jnp.zeros((coarse_nodes, 3), dtype=dtype).at[node_map].add(ext_force)
    )
    coarse_ext_torque = (
        jnp.zeros((coarse_nodes, 3), dtype=dtype)
        .at[node_map]
        .add(ext_torque + jnp.cross(rel_pos, ext_force))
    )
    return (
        safe_cm,
        coarse_mobile,
        coarse_pos,
        coarse_I_world,
        coarse_ext_force,
        coarse_ext_torque,
    )


def _assemble_coarse_operator_and_rhs(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    bond_intact: Array,
    fine_centroids: Array,
    effective_area: Array,
    ext_force: Array,
    ext_torque: Array,
    /,
) -> tuple[BondEquilibriumOperator, Array, Array, Array, Array]:
    """Assemble exact Steiner-aggregated coarse equilibrium operator and parallel-axis RHS."""
    dtype = kinematics.position.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    coarse_nodes = prepared.coarse_node_count
    coarse_bonds = prepared.coarse_bond_count

    (
        safe_cm,
        coarse_mobile,
        coarse_pos,
        coarse_I_world,
        coarse_ext_force,
        coarse_ext_torque,
    ) = _aggregate_coarse_supernodes(prepared, kinematics, ext_force, ext_torque)

    # Aggregate intact inter-cluster fine bond centroids and effective areas per coarse bond.
    b_map = prepared.fine_to_coarse_bond
    valid_fine = bond_intact & (b_map >= jnp.asarray(0, dtype=jnp.int32))
    safe_b_map = jnp.where(valid_fine, b_map, jnp.asarray(0, dtype=jnp.int32))
    area_contrib = jnp.where(valid_fine, effective_area, zero)
    coarse_area = jnp.zeros((coarse_bonds,), dtype=dtype).at[safe_b_map].add(area_contrib)
    coarse_has_area = coarse_area > zero
    safe_ca = domain_guard(coarse_has_area, coarse_area, one)
    coarse_centroid = (
        jnp.zeros((coarse_bonds, 3), dtype=dtype)
        .at[safe_b_map]
        .add(area_contrib[:, None] * fine_centroids)
        / safe_ca[:, None]
    )

    c_left = prepared.coarse_bond_left
    c_right = prepared.coarse_bond_right
    c_r_left = coarse_centroid - coarse_pos[c_left]
    c_r_right = coarse_centroid - coarse_pos[c_right]
    c_bond_active = coarse_has_area & (coarse_mobile[c_left] | coarse_mobile[c_right])
    mass_scale, length_scale = _compute_coarse_scales(
        prepared.policy.nondimensionalize,
        coarse_mobile,
        safe_cm,
        c_left,
        c_right,
        c_r_left,
        c_r_right,
        c_bond_active,
    )

    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype)[None, :, :], (coarse_nodes, 3, 3))
    if prepared.policy.equalize_masses:
        inv_sqrt_m = jnp.where(coarse_mobile, one, zero)
        inv_sqrt_I = jnp.where(coarse_mobile[:, None, None], eye3, zero)
    else:
        inv_sqrt_m = jnp.where(coarse_mobile, jnp.sqrt(mass_scale / safe_cm), zero)
        inv_sqrt_I_world = _symmetric_spd_inv_sqrt_jax(coarse_I_world, coarse_mobile)
        inertia_scale_sqrt = jnp.sqrt(mass_scale) * length_scale
        inv_sqrt_I = jnp.where(
            coarse_mobile[:, None, None], inertia_scale_sqrt * inv_sqrt_I_world, zero
        )

    coarse_op = BondEquilibriumOperator(
        c_left,
        c_right,
        c_r_left / length_scale,
        c_r_right / length_scale,
        c_bond_active,
        inv_sqrt_m,
        inv_sqrt_I,
        mass_scale,
        length_scale,
    )
    coarse_rhs = _assemble_operator_rhs(coarse_op, coarse_ext_force, coarse_ext_torque)
    return coarse_op, coarse_rhs, valid_fine, area_contrib, safe_ca


def _solve_coarse_warm_start(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    bond_intact: Array,
    fine_centroids: Array,
    effective_area: Array,
    ext_force: Array,
    ext_torque: Array,
    fine_operator: BondEquilibriumOperator,
    user_guess: Array | None,
    /,
) -> tuple[Array, Array]:
    """Solve coarsened equilibrium and prolongate into a fine-level warm start."""
    dtype = kinematics.position.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    coarse_op, coarse_rhs, valid_fine, area_contrib, safe_ca = (
        _assemble_coarse_operator_and_rhs(
            prepared,
            kinematics,
            bond_intact,
            fine_centroids,
            effective_area,
            ext_force,
            ext_torque,
        )
    )
    sol_hat, _, _, _, coarse_iters = _solve_operator_system(
        coarse_op, coarse_rhs, prepared.policy, None
    )
    coarse_lin_scale = coarse_op.mass_scale * coarse_op.length_scale
    coarse_ang_scale = coarse_lin_scale * coarse_op.length_scale
    coarse_force = sol_hat[:, :3] * coarse_lin_scale
    coarse_torque = sol_hat[:, 3:] * coarse_ang_scale

    # Prolongate coarse inter-cluster wrenches onto fine bonds by area weight,
    # flipping sign when fine (left, right) reverses coarse (c_left, c_right).
    node_map = prepared.coarse_node_indices
    b_map = prepared.fine_to_coarse_bond
    safe_b_map = jnp.where(valid_fine, b_map, jnp.asarray(0, dtype=jnp.int32))
    same_dir = (
        node_map[prepared.bonds.left_indices] <= node_map[prepared.bonds.right_indices]
    )
    sign = jnp.where(same_dir, one, -one)
    weight = jnp.where(valid_fine, area_contrib / safe_ca[safe_b_map], zero)
    fine_force_guess = (sign * weight)[:, None] * coarse_force[safe_b_map]
    fine_torque_guess = (sign * weight)[:, None] * coarse_torque[safe_b_map]

    fine_lin_scale = fine_operator.mass_scale * fine_operator.length_scale
    fine_ang_scale = fine_lin_scale * fine_operator.length_scale
    prolongated = jnp.concatenate(
        (fine_force_guess / fine_lin_scale, fine_torque_guess / fine_ang_scale),
        axis=-1,
    )
    if user_guess is not None:
        prolongated = jnp.where(valid_fine[:, None], prolongated, user_guess)
    return prolongated, coarse_iters


def _decompose_stress_and_damage(
    prepared: PreparedBondStressGraph,
    bond_force: Array,
    bond_torque: Array,
    bond_normal: Array,
    bond_state: DEMBondState,
    step_index: Array,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    DEMBondState,
]:
    """Decompose bond wrench into (sigma_n, sigma_s), damage increments, and new state."""
    dtype = bond_force.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    intact = bond_state.intact
    damage_prev = bond_state.damage.astype(dtype)
    remaining = jnp.where(intact, jnp.maximum(one - damage_prev, zero), zero)
    eff_area = prepared.bonds.plan.cross_section.astype(dtype) * remaining
    active_area = intact & (eff_area > zero)
    safe_area = domain_guard(active_area, eff_area, one)
    lever_d = prepared.bond_lever_diameters.astype(dtype)
    safe_d = domain_guard(lever_d > zero, lever_d, one)

    f_axial = jnp.sum(bond_force * bond_normal, axis=-1)
    f_shear_vec = bond_force - f_axial[:, None] * bond_normal
    f_shear_mag = safe_norm(f_shear_vec, axis=-1)

    t_twist = jnp.sum(bond_torque * bond_normal, axis=-1)
    t_bend_vec = bond_torque - t_twist[:, None] * bond_normal
    t_bend_mag = safe_norm(t_bend_vec, axis=-1)

    axial_stress = jnp.where(active_area, f_axial / safe_area, zero)
    direct_shear = jnp.where(active_area, f_shear_mag / safe_area, zero)
    bending_stress = jnp.where(active_area, two * t_bend_mag / (safe_area * safe_d), zero)
    twisting_stress = jnp.where(
        active_area, two * jnp.abs(t_twist) / (safe_area * safe_d), zero
    )

    tension_stress = jnp.maximum(axial_stress + bending_stress, zero)
    compression_stress = jnp.maximum(bending_stress - axial_stress, zero)
    normal_stress = jnp.where(
        axial_stress >= zero,
        axial_stress + bending_stress,
        axial_stress - bending_stress,
    )
    shear_stress = direct_shear + twisting_stress

    mat = prepared.material
    comp_el = jnp.asarray(mat.compression_elastic_limit, dtype=dtype)
    comp_fat = jnp.asarray(mat.compression_fatal_limit, dtype=dtype)
    tens_el = jnp.asarray(mat.tension_elastic_limit, dtype=dtype)
    tens_fat = jnp.asarray(mat.tension_fatal_limit, dtype=dtype)
    shear_el = jnp.asarray(mat.shear_elastic_limit, dtype=dtype)
    shear_fat = jnp.asarray(mat.shear_fatal_limit, dtype=dtype)

    comp_ratio = jnp.maximum(compression_stress - comp_el, zero) / (comp_fat - comp_el)
    tens_ratio = jnp.maximum(tension_stress - tens_el, zero) / (tens_fat - tens_el)
    shear_ratio = jnp.maximum(shear_stress - shear_el, zero) / (shear_fat - shear_el)
    damage_ratio = jnp.maximum(comp_ratio, tens_ratio) + shear_ratio

    overstressed = active_area & (damage_ratio > zero)
    damage_inc = jnp.where(
        active_area, jnp.minimum(remaining * damage_ratio, remaining), zero
    )
    new_damage = jnp.clip(damage_prev + damage_inc, zero, one)
    new_intact = intact & (new_damage < one)
    newly_broken = intact & ~new_intact
    new_break_step = jnp.where(
        newly_broken,
        jnp.asarray(step_index, dtype=jnp.int32),
        bond_state.break_step,
    )
    new_energy = bond_state.cumulative_fracture_energy.astype(
        dtype
    ) + damage_inc * prepared.bond_fracture_energy.astype(dtype)
    next_state = DEMBondState(new_intact, new_damage, new_energy, new_break_step)
    return (
        normal_stress,
        shear_stress,
        compression_stress,
        tension_stress,
        axial_stress,
        bending_stress,
        twisting_stress,
        damage_inc,
        overstressed,
        newly_broken,
        next_state,
    )


def _compute_excess_wrenches(
    prepared: PreparedBondStressGraph,
    bond_force: Array,
    bond_torque: Array,
    r_left: Array,
    r_right: Array,
    tension_stress: Array,
    compression_stress: Array,
    shear_stress: Array,
    newly_broken: Array,
    /,
) -> tuple[Array, Array]:
    """Compute action-reaction balanced post-break excess forces and torques.

    Checks both extreme normal fibers (tensile ``max(0, axial + bending)`` and
    compressive ``max(0, bending - axial)``) alongside combined shear stress,
    and scales the actual bond wrench ``(bond_force, bond_torque)`` by the
    proportional overload fraction ``clip(1 - 1 / max_failure_ratio, 0, 1)``
    so pure bending or twisting never fabricates spurious linear forces.
    """
    dtype = bond_force.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    node_count = prepared.bodies.capacity
    mat = prepared.material
    comp_fat = jnp.asarray(mat.compression_fatal_limit, dtype=dtype)
    tens_fat = jnp.asarray(mat.tension_fatal_limit, dtype=dtype)
    shear_fat = jnp.asarray(mat.shear_fatal_limit, dtype=dtype)

    tens_fatal_ratio = tension_stress / tens_fat
    comp_fatal_ratio = compression_stress / comp_fat
    shear_fatal_ratio = shear_stress / shear_fat
    max_failure_ratio = (
        jnp.maximum(tens_fatal_ratio, comp_fatal_ratio) + shear_fatal_ratio
    )
    over_fatal = max_failure_ratio > one
    safe_ratio = domain_guard(over_fatal, max_failure_ratio, one)
    overload_fraction = jnp.where(
        newly_broken & over_fatal,
        jnp.clip(one - one / safe_ratio, zero, one),
        zero,
    )
    f_excess = overload_fraction[:, None] * bond_force
    tau_excess = overload_fraction[:, None] * bond_torque

    left = prepared.bonds.left_indices
    right = prepared.bonds.right_indices
    excess_body_force = jnp.zeros((node_count, 3), dtype=dtype)
    excess_body_force = excess_body_force.at[left].add(f_excess)
    excess_body_force = excess_body_force.at[right].add(-f_excess)

    excess_body_torque = jnp.zeros((node_count, 3), dtype=dtype)
    excess_body_torque = excess_body_torque.at[left].add(
        tau_excess + jnp.cross(r_left, f_excess)
    )
    excess_body_torque = excess_body_torque.at[right].add(
        -tau_excess - jnp.cross(r_right, f_excess)
    )
    return excess_body_force, excess_body_torque


def _empty_bond_stress_result(
    prepared: PreparedBondStressGraph,
    bond_state: DEMBondState,
    dtype: jnp.dtype,
    /,
) -> BondStressResult:
    node_count = prepared.bodies.capacity
    zero = jnp.zeros((), dtype=dtype)
    z0 = jnp.zeros((0,), dtype=dtype)
    z03 = jnp.zeros((0, 3), dtype=dtype)
    b0 = jnp.zeros((0,), dtype=jnp.bool_)
    return BondStressResult(
        bond_force=z03,
        bond_torque=z03,
        normal_stress=z0,
        shear_stress=z0,
        compression_stress=z0,
        tension_stress=z0,
        axial_stress=z0,
        bending_stress=z0,
        twisting_stress=z0,
        damage_increment=z0,
        overstressed_mask=b0,
        newly_broken_mask=b0,
        bond_state=bond_state,
        excess_body_force=jnp.zeros((node_count, 3), dtype=dtype),
        excess_body_torque=jnp.zeros((node_count, 3), dtype=dtype),
        linear_residual=zero,
        angular_residual=zero,
        solve_status=jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32),
        iterations=jnp.asarray(0, dtype=jnp.int32),
        converged=jnp.asarray(True, dtype=jnp.bool_),
        successful=jnp.asarray(True, dtype=jnp.bool_),
    )


@checked
def solve_bond_stress(
    prepared: PreparedBondStressGraph,
    kinematics: RigidBodyKinematics,
    /,
    *,
    bond_state: DEMBondState | None = None,
    external_force: ArrayLike | None = None,
    external_torque: ArrayLike | None = None,
    external_acceleration: ArrayLike | None = None,
    external_angular_acceleration: ArrayLike | None = None,
    gravity: ArrayLike | None = None,
    centrifugal_angular_velocity: ArrayLike | None = None,
    centrifugal_pivot: ArrayLike | None = None,
    warm_start_impulses: ArrayLike | None = None,
    step_index: ArrayLike = 0,
) -> BondStressResult:
    """Solve ``(C^T I^{-1} C) J = -C^T v_ext`` via ``phydrax.linalg`` and update damage."""
    dtype = kinematics.position.dtype
    state = prepared.bonds.initialize_state(dtype) if bond_state is None else bond_state
    if not isinstance(state, DEMBondState):
        raise TypeError("bond_state must be a DEMBondState or None.")
    bond_count = prepared.bonds.capacity
    if state.intact.shape != (bond_count,):
        raise ValueError("bond_state does not match prepared bond capacity.")
    guess_phys: Array | None = None
    if warm_start_impulses is not None:
        guess_phys = jnp.asarray(warm_start_impulses, dtype=dtype)
        if guess_phys.shape != (bond_count, 6):
            raise ValueError("warm_start_impulses must have shape (bonds, 6).")
    if bond_count == 0:
        return _empty_bond_stress_result(prepared, state, dtype)

    ext_force, ext_torque = _assemble_external_wrench(
        prepared,
        kinematics,
        external_force=external_force,
        external_torque=external_torque,
        external_acceleration=external_acceleration,
        external_angular_acceleration=external_angular_acceleration,
        gravity=gravity,
        centrifugal_angular_velocity=centrifugal_angular_velocity,
        centrifugal_pivot=centrifugal_pivot,
    )

    operator, centroid, r_left, r_right, normal = _assemble_fine_operator_and_geometry(
        prepared, kinematics, state.intact
    )
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    fine_lin_scale = operator.mass_scale * operator.length_scale
    fine_ang_scale = fine_lin_scale * operator.length_scale
    rhs = _assemble_operator_rhs(operator, ext_force, ext_torque)

    user_guess: Array | None = None
    if guess_phys is not None and prepared.policy.use_warm_start:
        user_guess = jnp.concatenate(
            (guess_phys[:, :3] / fine_lin_scale, guess_phys[:, 3:] / fine_ang_scale),
            axis=-1,
        )

    coarse_iters = jnp.asarray(0, dtype=jnp.int32)
    fine_guess = user_guess
    if prepared.policy.graph_coarsening_levels > 0 and prepared.coarse_bond_count > 0:
        remaining = jnp.where(
            state.intact, jnp.maximum(one - state.damage.astype(dtype), zero), zero
        )
        eff_area_init = prepared.bonds.plan.cross_section.astype(dtype) * remaining
        fine_guess, coarse_iters = _solve_coarse_warm_start(
            prepared,
            kinematics,
            state.intact,
            centroid,
            eff_area_init,
            ext_force,
            ext_torque,
            operator,
            user_guess,
        )

    sol_hat, lin_res, ang_res, status, fine_iters = _solve_operator_system(
        operator, rhs, prepared.policy, fine_guess
    )
    iters = coarse_iters + fine_iters
    bond_force = sol_hat[:, :3] * fine_lin_scale
    bond_torque = sol_hat[:, 3:] * fine_ang_scale

    (
        normal_stress,
        shear_stress,
        compression_stress,
        tension_stress,
        axial_stress,
        bending_stress,
        twisting_stress,
        damage_inc,
        overstressed,
        newly_broken,
        next_state,
    ) = _decompose_stress_and_damage(
        prepared,
        bond_force,
        bond_torque,
        normal,
        state,
        jnp.asarray(step_index, dtype=jnp.int32),
    )

    excess_body_force, excess_body_torque = _compute_excess_wrenches(
        prepared,
        bond_force,
        bond_torque,
        r_left,
        r_right,
        tension_stress,
        compression_stress,
        shear_stress,
        newly_broken,
    )

    converged = status == jnp.asarray(int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
    finite = (
        jnp.all(jnp.isfinite(bond_force))
        & jnp.all(jnp.isfinite(bond_torque))
        & jnp.all(jnp.isfinite(normal_stress))
        & jnp.all(jnp.isfinite(shear_stress))
        & jnp.all(jnp.isfinite(excess_body_force))
        & jnp.all(jnp.isfinite(excess_body_torque))
    )
    successful = converged & finite
    return BondStressResult(
        bond_force=bond_force,
        bond_torque=bond_torque,
        normal_stress=normal_stress,
        shear_stress=shear_stress,
        compression_stress=compression_stress,
        tension_stress=tension_stress,
        axial_stress=axial_stress,
        bending_stress=bending_stress,
        twisting_stress=twisting_stress,
        damage_increment=damage_inc,
        overstressed_mask=overstressed,
        newly_broken_mask=newly_broken,
        bond_state=next_state,
        excess_body_force=excess_body_force,
        excess_body_torque=excess_body_torque,
        linear_residual=lin_res,
        angular_residual=ang_res,
        solve_status=status,
        iterations=iters,
        converged=converged,
        successful=successful,
    )


__all__ = [
    "BondEquilibriumOperator",
    "BondStressGraphPlan",
    "BondStressLinearSolver",
    "BondStressMaterialPlan",
    "BondStressResult",
    "BondStressSolverPolicy",
    "PreparedBondStressGraph",
    "bond_stress_centrifugal_acceleration",
    "equivalent_sphere_diameter",
    "solve_bond_stress",
]
