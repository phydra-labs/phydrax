#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Arlequin multiscale DEM–FEM coupling, granular maser feed, and wedge periodic boundaries."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.particle._dem_coarse_graining import (
    IrvingKirkwoodCoarseGrainingPlan,
)
from ...ein import contract
from ...linalg import (
    ArraySpace,
    DenseCholesky,
    DenseLinearOperator,
    DenseLU,
    DifferentiationPolicy,
    FailurePolicy,
    LinearSolvePolicy,
    LinearSolveStatus,
    LinearSystem,
    OperatorProperties,
    SmallLinearSolvePlan,
    solve as linalg_solve,
    solve_small_linear,
)
from ...typing import parse


ArlequinCouplingMode: TypeAlias = Literal["lagrange", "penalty"]
ArlequinWeightProfile: TypeAlias = Literal["linear", "cubic-hermite"]


# ---------------------------------------------------------------------------
# Arlequin Overlapping Multiscale DEM–FEM Coupling
# ---------------------------------------------------------------------------


@final
class ArlequinCouplingResult(StrictModule):
    """Coupled Arlequin DEM–FEM equilibrium displacements, multipliers, and energy ledger."""

    u_fem: Array
    u_dem: Array
    lagrange_multipliers: Array
    compatibility_residual: Array
    compatibility_defect: Array
    energy_fem: Array
    energy_dem: Array
    total_energy: Array
    successful: Array


def _normalize_dirichlet(
    indices: ArrayLike | None,
    values: ArrayLike | None,
    size: int,
    dtype: jnp.dtype,
    name: str,
    /,
) -> tuple[np.ndarray, Array]:
    if indices is None:
        return np.zeros((0,), dtype=np.int32), jnp.zeros((0,), dtype=dtype)
    idx_host = np.asarray(indices)
    if idx_host.ndim != 1 or not np.issubdtype(idx_host.dtype, np.integer):
        raise TypeError(f"{name}_indices must be a 1D integer array.")
    if np.any(idx_host < 0) or np.any(idx_host >= size):
        raise ValueError(f"{name}_indices out of bounds for size {size}.")
    if np.unique(idx_host).size != idx_host.size:
        raise ValueError(f"{name}_indices must be unique.")
    val_arr = (
        jnp.zeros((idx_host.size,), dtype=dtype)
        if values is None
        else jnp.asarray(values, dtype=dtype)
    )
    if val_arr.shape != (idx_host.size,):
        raise ValueError(f"{name}_values must match {name}_indices length.")
    return idx_host.astype(np.int32), val_arr


@final
class ArlequinDEMFEMCouplingPlan(StrictModule, NonTrainableState):
    """Ben Dhia (1998) Arlequin overlapping multiscale DEM–FEM coupling plan."""

    coupling_mode: ArlequinCouplingMode = eqx.field(static=True)
    weight_profile: ArlequinWeightProfile = eqx.field(static=True)
    overlap_start: float = eqx.field(static=True)
    overlap_end: float = eqx.field(static=True)
    overlap_axis: int = eqx.field(static=True)
    penalty_stiffness: float = eqx.field(static=True)
    h1_weight: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        overlap_start: float,
        overlap_end: float,
        /,
        *,
        coupling_mode: ArlequinCouplingMode = "lagrange",
        weight_profile: ArlequinWeightProfile = "cubic-hermite",
        overlap_axis: int = 0,
        penalty_stiffness: float = 1.0e6,
        h1_weight: float = 0.0,
        plan_id: str | None = None,
    ) -> None:
        start = float(overlap_start)
        end = float(overlap_end)
        if not isfinite(start) or not isfinite(end) or end <= start:
            raise ValueError(
                "Overlap bounds must satisfy finite overlap_start < overlap_end."
            )
        mode = parse(coupling_mode, ArlequinCouplingMode, "coupling_mode")
        profile = parse(weight_profile, ArlequinWeightProfile, "weight_profile")
        axis = int(overlap_axis)
        if axis < 0 or axis > 2:
            raise ValueError("overlap_axis must be 0, 1, or 2.")
        pen = float(penalty_stiffness)
        h1_w = float(h1_weight)
        if not isfinite(pen) or pen <= 0.0:
            raise ValueError("penalty_stiffness must be finite and positive.")
        if not isfinite(h1_w) or h1_w < 0.0:
            raise ValueError("h1_weight must be finite and non-negative.")

        generated = canonical_fingerprint(
            {
                "kind": "arlequin-dem-fem-coupling-plan",
                "coupling_mode": mode,
                "weight_profile": profile,
                "overlap_start": start,
                "overlap_end": end,
                "overlap_axis": axis,
                "penalty_stiffness": pen,
                "h1_weight": h1_w,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")

        self.coupling_mode = mode
        self.weight_profile = profile
        self.overlap_start = start
        self.overlap_end = end
        self.overlap_axis = axis
        self.penalty_stiffness = pen
        self.h1_weight = h1_w
        self.plan_id = identifier

    def evaluate_weights(self, coordinates: ArrayLike, /) -> tuple[Array, Array]:
        """Return exact partition-of-unity weights ``(w_fem, w_dem)`` with ``w_fem + w_dem == 1``."""
        coords = jnp.asarray(coordinates)
        dtype = coords.dtype
        if coords.ndim == 1:
            coord_axis = coords
        else:
            if self.overlap_axis >= coords.shape[-1]:
                raise ValueError("overlap_axis exceeds coordinate dimension.")
            coord_axis = coords[..., self.overlap_axis]
        start = jnp.asarray(self.overlap_start, dtype=dtype)
        span = jnp.asarray(self.overlap_end - self.overlap_start, dtype=dtype)
        s = jnp.clip((coord_axis - start) / span, 0.0, 1.0)
        match self.weight_profile:
            case "linear":
                w_dem = s
            case "cubic-hermite":
                w_dem = s * s * (3.0 - 2.0 * s)
            case _:
                assert_never(self.weight_profile)
        w_fem = jnp.asarray(1.0, dtype=dtype) - w_dem
        return w_fem, w_dem

    def build_coarse_grained_projection(
        self,
        fem_overlap_nodes: ArrayLike,
        dem_positions: ArrayLike,
        /,
        *,
        coarse_graining: IrvingKirkwoodCoarseGrainingPlan,
        linear_reproduction: bool = True,
    ) -> Array:
        """Build coarse-grained projection operator ``Pi`` mapping DEM displacements to FEM nodes."""
        if not isinstance(coarse_graining, IrvingKirkwoodCoarseGrainingPlan):
            raise TypeError(
                "coarse_graining must be an IrvingKirkwoodCoarseGrainingPlan."
            )
        nodes = jnp.asarray(fem_overlap_nodes)
        dtype = nodes.dtype
        dem_x = jnp.asarray(dem_positions, dtype=dtype)
        dim = coarse_graining.ambient_dimension
        if (
            nodes.ndim != 2
            or nodes.shape[1] != dim
            or dem_x.ndim != 2
            or dem_x.shape[1] != dim
        ):
            raise ValueError(f"FEM nodes and DEM positions must have shape (N, {dim}).")
        disp = nodes[:, None, :] - dem_x[None, :, :]
        phi = coarse_graining.kernel_value(disp).astype(dtype)
        phi_sum = jnp.sum(phi, axis=1)
        safe_sum = jnp.where(phi_sum > 0.0, phi_sum, 1.0)
        shepard = jnp.where(phi_sum[:, None] > 0.0, phi / safe_sum[:, None], 0.0)
        if not linear_reproduction:
            return shepard
        # First-order moving-least-squares correction for exact affine reproduction Pi x_dem == x_fem.
        n_nodes, n_dem = phi.shape
        rel = dem_x[None, :, :] - nodes[:, None, :]
        ones = jnp.ones((n_nodes, n_dem, 1), dtype=dtype)
        basis = jnp.concatenate((ones, rel), axis=-1)
        moment = contract("nj,nja,njb->nab", phi, basis, basis)
        rhs = jnp.zeros((n_nodes, dim + 1), dtype=dtype).at[:, 0].set(1.0)
        sol = solve_small_linear(SmallLinearSolvePlan(dim + 1), moment, rhs)
        mls_weights = phi * contract("na,nja->nj", sol.value, basis)
        return jnp.where(sol.successful[:, None], mls_weights, shepard)

    def build_l2_projection(
        self,
        fem_interpolation: ArrayLike,
        /,
        *,
        dem_weights: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        """Build L2-Galerkin overlap compatibility matrices ``(C_fem, C_dem)`` from ``N``."""
        n_mat = jnp.asarray(fem_interpolation)
        dtype = n_mat.dtype
        if n_mat.ndim != 2:
            raise ValueError("fem_interpolation must be a 2D matrix (n_ov_dem, n_fem).")
        n_ov_dem = n_mat.shape[0]
        w = (
            jnp.ones((n_ov_dem,), dtype=dtype)
            if dem_weights is None
            else jnp.asarray(dem_weights, dtype=dtype)
        )
        if w.shape != (n_ov_dem,):
            raise ValueError("dem_weights must have shape (n_ov_dem,).")
        nw = n_mat.T * w[None, :]
        c_fem = nw @ n_mat
        c_dem = nw
        return c_fem, c_dem

    def solve_coupled_equilibrium(
        self,
        k_fem: ArrayLike,
        k_dem: ArrayLike,
        f_fem: ArrayLike,
        f_dem: ArrayLike,
        c_fem: ArrayLike,
        c_dem: ArrayLike,
        /,
        *,
        dirichlet_fem_indices: ArrayLike | None = None,
        dirichlet_fem_values: ArrayLike | None = None,
        dirichlet_dem_indices: ArrayLike | None = None,
        dirichlet_dem_values: ArrayLike | None = None,
        h1_c_fem: ArrayLike | None = None,
        h1_c_dem: ArrayLike | None = None,
    ) -> ArlequinCouplingResult:
        """Solve coupled Arlequin equilibrium via Lagrange saddle-point or L2/H1 penalty."""
        kf = jnp.asarray(k_fem)
        dtype = kf.dtype
        kd = jnp.asarray(k_dem, dtype=dtype)
        ff = jnp.asarray(f_fem, dtype=dtype)
        fd = jnp.asarray(f_dem, dtype=dtype)
        cf = jnp.asarray(c_fem, dtype=dtype)
        cd = jnp.asarray(c_dem, dtype=dtype)

        n_fem = kf.shape[0]
        n_dem = kd.shape[0]
        n_c = cf.shape[0]
        if kf.shape != (n_fem, n_fem) or kd.shape != (n_dem, n_dem):
            raise ValueError("k_fem and k_dem must be square matrices.")
        if ff.shape != (n_fem,) or fd.shape != (n_dem,):
            raise ValueError("f_fem and f_dem must match stiffness matrix sizes.")
        if cf.shape != (n_c, n_fem) or cd.shape != (n_c, n_dem):
            raise ValueError("c_fem and c_dem must share constraint count and DOF sizes.")

        if (h1_c_fem is None) != (h1_c_dem is None):
            raise ValueError("Provide both h1_c_fem and h1_c_dem or neither.")
        h1_cf: Array | None = None
        h1_cd: Array | None = None
        if h1_c_fem is not None and h1_c_dem is not None:
            h1_cf = jnp.asarray(h1_c_fem, dtype=dtype)
            h1_cd = jnp.asarray(h1_c_dem, dtype=dtype)
            if (
                h1_cf.ndim != 2
                or h1_cd.ndim != 2
                or h1_cf.shape[0] != h1_cd.shape[0]
                or h1_cf.shape[1] != n_fem
                or h1_cd.shape[1] != n_dem
            ):
                raise ValueError(
                    "h1_c_fem and h1_c_dem must share constraint count and match DOF sizes."
                )

        dir_f_idx, dir_f_val = _normalize_dirichlet(
            dirichlet_fem_indices, dirichlet_fem_values, n_fem, dtype, "dirichlet_fem"
        )
        dir_d_idx, dir_d_val = _normalize_dirichlet(
            dirichlet_dem_indices, dirichlet_dem_values, n_dem, dtype, "dirichlet_dem"
        )

        n_tot = n_fem + n_dem
        k_tot = jnp.zeros((n_tot, n_tot), dtype=dtype)
        k_tot = k_tot.at[:n_fem, :n_fem].set(kf)
        k_tot = k_tot.at[n_fem:, n_fem:].set(kd)
        f_tot = jnp.concatenate((ff, fd), axis=0)
        b_mat = jnp.concatenate((cf, -cd), axis=1)

        dir_all = np.concatenate((dir_f_idx, dir_d_idx + n_fem)).astype(np.int32)
        dir_vals = jnp.concatenate((dir_f_val, dir_d_val), axis=0)
        free_mask_host = np.ones((n_tot,), dtype=np.bool_)
        free_mask_host[dir_all] = False
        free_idx = jnp.asarray(np.flatnonzero(free_mask_host), dtype=jnp.int32)
        dir_idx = jnp.asarray(dir_all, dtype=jnp.int32)
        n_free = free_idx.shape[0]

        k_ff = k_tot[jnp.ix_(free_idx, free_idx)]
        b_f = b_mat[:, free_idx]
        if dir_all.size > 0:
            k_fd = k_tot[jnp.ix_(free_idx, dir_idx)]
            b_d = b_mat[:, dir_idx]
            rhs_f = f_tot[free_idx] - k_fd @ dir_vals
            rhs_c = -(b_d @ dir_vals)
        else:
            rhs_f = f_tot[free_idx]
            rhs_c = jnp.zeros((n_c,), dtype=dtype)

        compat_cf = cf
        compat_cd = cd
        match self.coupling_mode:
            case "lagrange":
                b_lag_f = b_f
                rhs_lag_c = rhs_c
                if h1_cf is not None and h1_cd is not None:
                    if h1_cf.shape != cf.shape or h1_cd.shape != cd.shape:
                        raise ValueError(
                            "In 'lagrange' mode, h1_c_fem and h1_c_dem must have the same shape as c_fem and c_dem."
                        )
                    h1_w = jnp.asarray(self.h1_weight, dtype=dtype)
                    compat_cf = cf + h1_w * h1_cf
                    compat_cd = cd + h1_w * h1_cd
                    b_eff = jnp.concatenate((compat_cf, -compat_cd), axis=1)
                    b_lag_f = b_eff[:, free_idx]
                    rhs_lag_c = (
                        -(b_eff[:, dir_idx] @ dir_vals)
                        if dir_all.size > 0
                        else jnp.zeros((n_c,), dtype=dtype)
                    )
                n_sys = n_free + n_c
                saddle = jnp.zeros((n_sys, n_sys), dtype=dtype)
                saddle = saddle.at[:n_free, :n_free].set(k_ff)
                saddle = saddle.at[:n_free, n_free:].set(b_lag_f.T)
                saddle = saddle.at[n_free:, :n_free].set(b_lag_f)
                rhs_sys = jnp.concatenate((rhs_f, rhs_lag_c), axis=0)
                space = ArraySpace((n_sys,), dtype=dtype)
                op = DenseLinearOperator(saddle, source=space, target=space)
                sol = linalg_solve(
                    LinearSystem(op),
                    rhs_sys,
                    policy=LinearSolvePolicy(
                        DenseLU(),
                        differentiation=DifferentiationPolicy("mathematical"),
                        failure=FailurePolicy("status"),
                    ),
                )
                sol_vec = jnp.asarray(sol.value, dtype=dtype)
                u_free = sol_vec[:n_free]
                multipliers = sol_vec[n_free:]
                solve_ok = sol.status == int(LinearSolveStatus.SUCCESS)
            case "penalty":
                alpha = jnp.asarray(self.penalty_stiffness, dtype=dtype)
                k_pen = k_ff + alpha * (b_f.T @ b_f)
                f_pen = rhs_f + alpha * (b_f.T @ rhs_c)
                if h1_cf is not None and h1_cd is not None:
                    b_h1 = jnp.concatenate((h1_cf, -h1_cd), axis=1)
                    b_h1_f = b_h1[:, free_idx]
                    rhs_h1 = (
                        -(b_h1[:, dir_idx] @ dir_vals)
                        if dir_all.size > 0
                        else jnp.zeros((b_h1.shape[0],), dtype=dtype)
                    )
                    h1_alpha = alpha * jnp.asarray(self.h1_weight, dtype=dtype)
                    k_pen = k_pen + h1_alpha * (b_h1_f.T @ b_h1_f)
                    f_pen = f_pen + h1_alpha * (b_h1_f.T @ rhs_h1)
                k_pen = 0.5 * (k_pen + k_pen.T)
                space = ArraySpace((n_free,), dtype=dtype)
                props = OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={
                        "self_adjoint": "construction",
                        "positive_definite": "construction",
                    },
                )
                op = DenseLinearOperator(
                    k_pen, source=space, target=space, properties=props
                )
                sol = linalg_solve(
                    LinearSystem(op),
                    f_pen,
                    policy=LinearSolvePolicy(
                        DenseCholesky(),
                        differentiation=DifferentiationPolicy("mathematical"),
                        failure=FailurePolicy("status"),
                    ),
                )
                u_free = jnp.asarray(sol.value, dtype=dtype)
                multipliers = alpha * (b_f @ u_free - rhs_c)
                solve_ok = sol.status == int(LinearSolveStatus.SUCCESS)
            case _:
                assert_never(self.coupling_mode)

        u_tot = jnp.zeros((n_tot,), dtype=dtype).at[free_idx].set(u_free)
        if dir_all.size > 0:
            u_tot = u_tot.at[dir_idx].set(dir_vals)
        u_fem = u_tot[:n_fem]
        u_dem = u_tot[n_fem:]
        compat_res = compat_cf @ u_fem - compat_cd @ u_dem
        compat_defect = jnp.linalg.norm(compat_res)
        energy_fem = 0.5 * jnp.dot(u_fem, kf @ u_fem)
        energy_dem = 0.5 * jnp.dot(u_dem, kd @ u_dem)
        total_energy = energy_fem + energy_dem
        successful = (
            solve_ok
            & jnp.all(jnp.isfinite(u_fem))
            & jnp.all(jnp.isfinite(u_dem))
            & jnp.all(jnp.isfinite(multipliers))
        )
        return ArlequinCouplingResult(
            u_fem=u_fem,
            u_dem=u_dem,
            lagrange_multipliers=multipliers,
            compatibility_residual=compat_res,
            compatibility_defect=compat_defect,
            energy_fem=energy_fem,
            energy_dem=energy_dem,
            total_energy=total_energy,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Periodic-to-Open-Inlet Granular Recirculation Feed Boundary
# ---------------------------------------------------------------------------


@final
class GranularMaserState(StrictModule):
    """State of a periodic upstream generator slice and fixed-capacity downstream pool."""

    generator_positions: Array
    generator_velocities: Array
    generator_radii: Array
    generator_masses: Array
    pool_positions: Array
    pool_velocities: Array
    pool_radii: Array
    pool_masses: Array
    pool_active: Array
    last_injected_count: Array
    total_injected_count: Array
    dropped_count: Array
    pool_overflow: Array


@final
class GranularMaserPlan(StrictModule, NonTrainableState):
    """Periodic-to-open-inlet granular recirculation feed boundary (Denissen et al. 2019)."""

    x_min: float = eqx.field(static=True)
    x_maser: float = eqx.field(static=True)
    flow_axis: int = eqx.field(static=True)
    pool_capacity: int = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        x_min: float,
        x_maser: float,
        pool_capacity: int,
        *,
        flow_axis: int = 0,
        ambient_dimension: int = 3,
        plan_id: str | None = None,
    ) -> None:
        lo = float(x_min)
        hi = float(x_maser)
        cap = int(pool_capacity)
        dim = int(ambient_dimension)
        axis = int(flow_axis)
        if not isfinite(lo) or not isfinite(hi) or hi <= lo:
            raise ValueError(
                "Maser generator bounds must satisfy finite x_min < x_maser."
            )
        if cap <= 0:
            raise ValueError("pool_capacity must be positive.")
        if dim not in (2, 3):
            raise ValueError("ambient_dimension must be 2 or 3.")
        if axis < 0 or axis >= dim:
            raise ValueError("flow_axis must lie in [0, ambient_dimension).")
        generated = canonical_fingerprint(
            {
                "kind": "granular-maser-plan",
                "x_min": lo,
                "x_maser": hi,
                "flow_axis": axis,
                "pool_capacity": cap,
                "ambient_dimension": dim,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.x_min = lo
        self.x_maser = hi
        self.flow_axis = axis
        self.pool_capacity = cap
        self.ambient_dimension = dim
        self.plan_id = identifier

    def initialize(
        self,
        generator_positions: ArrayLike,
        generator_velocities: ArrayLike,
        generator_radii: ArrayLike,
        generator_masses: ArrayLike,
        /,
    ) -> GranularMaserState:
        """Initialize the periodic generator and an empty fixed-capacity downstream pool."""
        pos = jnp.asarray(generator_positions)
        dtype = pos.dtype
        vel = jnp.asarray(generator_velocities, dtype=dtype)
        rad = jnp.asarray(generator_radii, dtype=dtype)
        mass = jnp.asarray(generator_masses, dtype=dtype)
        n_gen = pos.shape[0]
        if pos.shape != (n_gen, self.ambient_dimension) or vel.shape != pos.shape:
            raise ValueError(
                "Generator positions/velocities must have shape (N_gen, dim)."
            )
        if rad.shape != (n_gen,) or mass.shape != (n_gen,):
            raise ValueError("Generator radii/masses must have shape (N_gen,).")
        return GranularMaserState(
            generator_positions=pos,
            generator_velocities=vel,
            generator_radii=rad,
            generator_masses=mass,
            pool_positions=jnp.zeros(
                (self.pool_capacity, self.ambient_dimension), dtype=dtype
            ),
            pool_velocities=jnp.zeros(
                (self.pool_capacity, self.ambient_dimension), dtype=dtype
            ),
            pool_radii=jnp.zeros((self.pool_capacity,), dtype=dtype),
            pool_masses=jnp.zeros((self.pool_capacity,), dtype=dtype),
            pool_active=jnp.zeros((self.pool_capacity,), dtype=jnp.bool_),
            last_injected_count=jnp.asarray(0, dtype=jnp.int32),
            total_injected_count=jnp.asarray(0, dtype=jnp.int32),
            dropped_count=jnp.asarray(0, dtype=jnp.int32),
            pool_overflow=jnp.asarray(False, dtype=jnp.bool_),
        )

    def step(
        self,
        state: GranularMaserState,
        next_generator_positions: ArrayLike,
        next_generator_velocities: ArrayLike,
        /,
        *,
        next_pool_positions: ArrayLike | None = None,
        next_pool_velocities: ArrayLike | None = None,
        pool_exit_coordinate: ArrayLike | None = None,
    ) -> GranularMaserState:
        """Wrap periodic generator and clone maser-plane crossings into downstream pool."""
        if not isinstance(state, GranularMaserState):
            raise TypeError("state must be a GranularMaserState.")
        dtype = state.generator_positions.dtype
        gen_x_unwrapped = jnp.asarray(next_generator_positions, dtype=dtype)
        gen_v = jnp.asarray(next_generator_velocities, dtype=dtype)
        if (
            gen_x_unwrapped.shape != state.generator_positions.shape
            or gen_v.shape != state.generator_velocities.shape
        ):
            raise ValueError("Updated generator positions/velocities shape mismatch.")

        pool_x = (
            state.pool_positions
            if next_pool_positions is None
            else jnp.asarray(next_pool_positions, dtype=dtype)
        )
        pool_v = (
            state.pool_velocities
            if next_pool_velocities is None
            else jnp.asarray(next_pool_velocities, dtype=dtype)
        )
        if (
            pool_x.shape != state.pool_positions.shape
            or pool_v.shape != state.pool_velocities.shape
        ):
            raise ValueError("Updated pool positions/velocities shape mismatch.")

        axis = self.flow_axis
        x_min = jnp.asarray(self.x_min, dtype=dtype)
        x_maser = jnp.asarray(self.x_maser, dtype=dtype)
        length = x_maser - x_min

        pool_active = state.pool_active
        if pool_exit_coordinate is not None:
            exit_x = jnp.asarray(pool_exit_coordinate, dtype=dtype).reshape(())
            pool_active = pool_active & (pool_x[:, axis] < exit_x)

        # Detect positive crossings of the maser plane; wrap periodic generator cleanly.
        crossed = gen_x_unwrapped[:, axis] >= x_maser
        wrapped_axis = x_min + jnp.mod(gen_x_unwrapped[:, axis] - x_min, length)
        gen_x_wrapped = gen_x_unwrapped.at[:, axis].set(wrapped_axis)

        # Deterministic free-slot allocation using stable sort + dummy trailing slot.
        free_slots = jax.lax.stop_gradient(
            jnp.argsort(pool_active.astype(jnp.int32), stable=True).astype(jnp.int32)
        )
        free_count = jnp.sum(~pool_active, dtype=jnp.int32)
        cross_count = jnp.sum(crossed, dtype=jnp.int32)
        admitted_count = jnp.minimum(cross_count, free_count)
        dropped = jnp.maximum(cross_count - free_count, 0)
        overflow = cross_count > free_count

        cross_rank = jnp.cumsum(crossed.astype(jnp.int32)) - 1
        admit = crossed & (cross_rank < free_count)
        cap = self.pool_capacity
        safe_rank = jnp.clip(cross_rank, 0, cap - 1)
        target_slot = jnp.where(
            admit, free_slots[safe_rank], jnp.asarray(cap, dtype=jnp.int32)
        )

        ext_pos = jnp.concatenate(
            (pool_x, jnp.zeros((1, self.ambient_dimension), dtype=dtype)), axis=0
        )
        ext_vel = jnp.concatenate(
            (pool_v, jnp.zeros((1, self.ambient_dimension), dtype=dtype)), axis=0
        )
        ext_rad = jnp.concatenate(
            (state.pool_radii, jnp.zeros((1,), dtype=dtype)), axis=0
        )
        ext_mass = jnp.concatenate(
            (state.pool_masses, jnp.zeros((1,), dtype=dtype)), axis=0
        )
        ext_act = jnp.concatenate((pool_active, jnp.zeros((1,), dtype=jnp.bool_)), axis=0)

        ext_pos = ext_pos.at[target_slot].set(gen_x_unwrapped)
        ext_vel = ext_vel.at[target_slot].set(gen_v)
        ext_rad = ext_rad.at[target_slot].set(state.generator_radii)
        ext_mass = ext_mass.at[target_slot].set(state.generator_masses)
        ext_act = ext_act.at[target_slot].set(admit)

        return GranularMaserState(
            generator_positions=gen_x_wrapped,
            generator_velocities=gen_v,
            generator_radii=state.generator_radii,
            generator_masses=state.generator_masses,
            pool_positions=ext_pos[:cap],
            pool_velocities=ext_vel[:cap],
            pool_radii=ext_rad[:cap],
            pool_masses=ext_mass[:cap],
            pool_active=ext_act[:cap],
            last_injected_count=admitted_count,
            total_injected_count=state.total_injected_count + admitted_count,
            dropped_count=state.dropped_count + dropped,
            pool_overflow=state.pool_overflow | overflow,
        )


# ---------------------------------------------------------------------------
# Azimuthal Cylindrical Wedge Periodic Boundary
# ---------------------------------------------------------------------------


def _quaternion_multiply(left: Array, right: Array, /) -> Array:
    """Hamilton product of scalar-first quaternions (w, x, y, z)."""
    lw, lx, ly, lz = left[..., 0], left[..., 1], left[..., 2], left[..., 3]
    rw, rx, ry, rz = right[..., 0], right[..., 1], right[..., 2], right[..., 3]
    return jnp.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def _plane_axes(symmetry_axis: int, dim: int, /) -> tuple[int, int]:
    if dim == 2:
        return 0, 1
    if symmetry_axis == 0:
        return 1, 2
    if symmetry_axis == 1:
        return 2, 0
    if symmetry_axis == 2:
        return 0, 1
    raise ValueError("symmetry_axis must be 0, 1, or 2 in 3D.")


@final
class WedgePeriodicWrapResult(StrictModule):
    """Wrapped kinematic state inside the primary azimuthal wedge sector."""

    positions: Array
    velocities: Array
    angular_velocities: Array | None
    orientations: Array | None
    sector_shifts: Array
    wrapped_mask: Array
    rotation_angles: Array


@final
class WedgeGhostImagesResult(StrictModule):
    """Rotated periodic ghost images mirrored across the +/- theta_sector wedge planes."""

    positions: Array
    velocities: Array
    angular_velocities: Array | None
    orientations: Array | None
    source_indices: Array
    valid: Array


@final
class WedgePeriodicBoundaryPlan(StrictModule, NonTrainableState):
    """Azimuthal sector cylindrical wedge periodic boundary with exact rotational invariance."""

    theta_sector: float = eqx.field(static=True)
    theta_min: float = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    symmetry_axis: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        theta_sector: float,
        /,
        *,
        theta_min: float = 0.0,
        ambient_dimension: int = 3,
        symmetry_axis: int = 2,
        plan_id: str | None = None,
    ) -> None:
        sector = float(theta_sector)
        tmin = float(theta_min)
        dim = int(ambient_dimension)
        axis = int(symmetry_axis)
        if not isfinite(sector) or not (0.0 < sector <= 2.0 * np.pi):
            raise ValueError("theta_sector must lie in (0, 2*pi].")
        if not isfinite(tmin):
            raise ValueError("theta_min must be finite.")
        if dim not in (2, 3):
            raise ValueError("WedgePeriodicBoundaryPlan requires dimension 2 or 3.")
        if dim == 3 and axis not in (0, 1, 2):
            raise ValueError("symmetry_axis must be 0, 1, or 2 in 3D.")
        if dim == 2:
            axis = 2
        generated = canonical_fingerprint(
            {
                "kind": "wedge-periodic-boundary-plan",
                "theta_sector": sector,
                "theta_min": tmin,
                "ambient_dimension": dim,
                "symmetry_axis": axis,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be non-empty.")
        self.theta_sector = sector
        self.theta_min = tmin
        self.ambient_dimension = dim
        self.symmetry_axis = axis
        self.plan_id = identifier

    def rotation_matrix(self, angle: ArrayLike, /) -> Array:
        """Construct exact right-handed rotation matrix ``R(angle)`` around the symmetry axis."""
        phi = jnp.asarray(angle)
        dtype = phi.dtype if jnp.issubdtype(phi.dtype, jnp.inexact) else jnp.float64
        phi = phi.astype(dtype)
        c = jnp.cos(phi)
        s = jnp.sin(phi)
        batch = phi.shape
        eye = jnp.broadcast_to(
            jnp.eye(self.ambient_dimension, dtype=dtype),
            batch + (self.ambient_dimension, self.ambient_dimension),
        )
        a0, a1 = _plane_axes(self.symmetry_axis, self.ambient_dimension)
        rot = eye.at[..., a0, a0].set(c)
        rot = rot.at[..., a1, a1].set(c)
        rot = rot.at[..., a0, a1].set(-s)
        rot = rot.at[..., a1, a0].set(s)
        return rot

    def axis_angle_quaternion(self, angle: ArrayLike, /) -> Array:
        """Construct scalar-first rotation quaternion ``(w, x, y, z)`` around the symmetry axis."""
        phi = jnp.asarray(angle)
        dtype = phi.dtype if jnp.issubdtype(phi.dtype, jnp.inexact) else jnp.float64
        half = 0.5 * phi.astype(dtype)
        zeros = jnp.zeros_like(half)
        c = jnp.cos(half)
        s = jnp.sin(half)
        if self.symmetry_axis == 0:
            return jnp.stack((c, s, zeros, zeros), axis=-1)
        if self.symmetry_axis == 1:
            return jnp.stack((c, zeros, s, zeros), axis=-1)
        return jnp.stack((c, zeros, zeros, s), axis=-1)

    def rotate_state(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        /,
        *,
        angle: ArrayLike,
        angular_velocities: ArrayLike | None = None,
        orientations: ArrayLike | None = None,
    ) -> tuple[Array, Array, Array | None, Array | None]:
        """Rotate positions, velocities, angular velocities, and orientations by ``angle``."""
        pos = jnp.asarray(positions)
        dtype = pos.dtype
        vel = jnp.asarray(velocities, dtype=dtype)
        if (
            pos.ndim != 2
            or pos.shape[1] != self.ambient_dimension
            or vel.shape != pos.shape
        ):
            raise ValueError("positions and velocities must have shape (N, dimension).")
        phi = jnp.asarray(angle, dtype=dtype)
        if phi.ndim == 0:
            phi = jnp.broadcast_to(phi, (pos.shape[0],))
        elif phi.shape != (pos.shape[0],):
            raise ValueError("angle must be scalar or match particle count.")

        rot = self.rotation_matrix(phi)
        rot_pos = contract("nij,nj->ni", rot, pos)
        rot_vel = contract("nij,nj->ni", rot, vel)

        rot_omega: Array | None = None
        if angular_velocities is not None:
            omega = jnp.asarray(angular_velocities, dtype=dtype)
            if self.ambient_dimension == 2:
                rot_omega = omega
            else:
                if omega.shape != (pos.shape[0], 3):
                    raise ValueError("3D angular_velocities must have shape (N, 3).")
                rot_omega = contract("nij,nj->ni", rot, omega)

        rot_orient: Array | None = None
        if orientations is not None:
            orient = jnp.asarray(orientations, dtype=dtype)
            if self.ambient_dimension == 2:
                rot_orient = orient + phi[:, None]
            else:
                if orient.shape != (pos.shape[0], 4):
                    raise ValueError("3D orientations must have shape (N, 4).")
                q_rot = self.axis_angle_quaternion(phi)
                q_new = _quaternion_multiply(q_rot, orient)
                q_sq = jnp.sum(q_new * q_new, axis=-1, keepdims=True)
                pos_q = q_sq > 0.0
                q_norm = jnp.where(
                    pos_q, jnp.sqrt(jnp.where(pos_q, q_sq, jnp.ones_like(q_sq))), 1.0
                )
                rot_orient = q_new / q_norm

        return rot_pos, rot_vel, rot_omega, rot_orient

    def wrap(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        /,
        *,
        angular_velocities: ArrayLike | None = None,
        orientations: ArrayLike | None = None,
    ) -> WedgePeriodicWrapResult:
        """Wrap particles into ``[theta_min, theta_min + theta_sector)`` preserving invariants."""
        pos = jnp.asarray(positions)
        dtype = pos.dtype
        if pos.ndim != 2 or pos.shape[1] != self.ambient_dimension:
            raise ValueError("positions must have shape (N, dimension).")
        a0, a1 = _plane_axes(self.symmetry_axis, self.ambient_dimension)
        theta = jnp.arctan2(pos[:, a1], pos[:, a0])
        tmin = jnp.asarray(self.theta_min, dtype=dtype)
        sector = jnp.asarray(self.theta_sector, dtype=dtype)
        two_pi = jnp.asarray(2.0 * np.pi, dtype=dtype)
        pi_val = jnp.asarray(np.pi, dtype=dtype)
        # Canonical offset in [0, 2*pi) handles branch cuts across +/-pi seamlessly.
        delta_pos = jnp.mod(theta - tmin, two_pi)
        delta_pos = jnp.where(delta_pos >= two_pi, jnp.zeros_like(delta_pos), delta_pos)
        half_sector = 0.5 * sector
        delta = jnp.where(
            delta_pos >= pi_val + half_sector, delta_pos - two_pi, delta_pos
        )
        shifts = jnp.floor(delta / sector).astype(jnp.int32)
        rot_angles = -shifts.astype(dtype) * sector
        rot_pos, rot_vel, rot_omega, rot_orient = self.rotate_state(
            pos,
            velocities,
            angle=rot_angles,
            angular_velocities=angular_velocities,
            orientations=orientations,
        )
        return WedgePeriodicWrapResult(
            positions=rot_pos,
            velocities=rot_vel,
            angular_velocities=rot_omega,
            orientations=rot_orient,
            sector_shifts=shifts,
            wrapped_mask=shifts != 0,
            rotation_angles=rot_angles,
        )

    def ghost_images(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        ghost_margin: ArrayLike,
        *,
        angular_velocities: ArrayLike | None = None,
        orientations: ArrayLike | None = None,
    ) -> WedgeGhostImagesResult:
        """Build rotated +/- theta_sector periodic ghost images within ``ghost_margin``."""
        if isinstance(ghost_margin, (int, float, np.number)):
            margin_host = float(ghost_margin)
            if not isfinite(margin_host) or margin_host <= 0.0:
                raise ValueError("ghost_margin must be finite and positive.")
        pos = jnp.asarray(positions)
        dtype = pos.dtype
        margin = jnp.asarray(ghost_margin, dtype=dtype).reshape(())
        vel = jnp.asarray(velocities, dtype=dtype)
        n = pos.shape[0]
        a0, a1 = _plane_axes(self.symmetry_axis, self.ambient_dimension)
        r_sq = pos[:, a0] ** 2 + pos[:, a1] ** 2
        zero_r = jnp.zeros_like(r_sq)
        pos_r = r_sq > zero_r
        r_cyl = jnp.where(
            pos_r, jnp.sqrt(jnp.where(pos_r, r_sq, jnp.ones_like(r_sq))), zero_r
        )
        theta = jnp.arctan2(pos[:, a1], pos[:, a0])
        tmin = jnp.asarray(self.theta_min, dtype=dtype)
        sector = jnp.asarray(self.theta_sector, dtype=dtype)
        two_pi = jnp.asarray(2.0 * np.pi, dtype=dtype)
        half_pi = jnp.asarray(0.5 * np.pi, dtype=dtype)
        delta = jnp.mod(theta - tmin, two_pi)
        delta = jnp.where(delta >= two_pi, jnp.zeros_like(delta), delta)
        in_sector = delta <= sector
        dist_lo = r_cyl * jnp.sin(jnp.clip(delta, 0.0, half_pi))
        dist_hi = r_cyl * jnp.sin(jnp.clip(sector - delta, 0.0, half_pi))
        near_lo = in_sector & (dist_lo <= margin)
        near_hi = in_sector & (dist_hi <= margin)

        pos_plus, vel_plus, omega_plus, orient_plus = self.rotate_state(
            pos,
            vel,
            angle=self.theta_sector,
            angular_velocities=angular_velocities,
            orientations=orientations,
        )
        pos_minus, vel_minus, omega_minus, orient_minus = self.rotate_state(
            pos,
            vel,
            angle=-self.theta_sector,
            angular_velocities=angular_velocities,
            orientations=orientations,
        )
        idx = jnp.arange(n, dtype=jnp.int32)
        ghost_omega = (
            None
            if omega_plus is None or omega_minus is None
            else jnp.concatenate((omega_plus, omega_minus), axis=0)
        )
        ghost_orient = (
            None
            if orient_plus is None or orient_minus is None
            else jnp.concatenate((orient_plus, orient_minus), axis=0)
        )
        return WedgeGhostImagesResult(
            positions=jnp.concatenate((pos_plus, pos_minus), axis=0),
            velocities=jnp.concatenate((vel_plus, vel_minus), axis=0),
            angular_velocities=ghost_omega,
            orientations=ghost_orient,
            source_indices=jnp.concatenate((idx, idx), axis=0),
            valid=jnp.concatenate((near_lo, near_hi), axis=0),
        )


__all__ = [
    "ArlequinCouplingMode",
    "ArlequinCouplingResult",
    "ArlequinDEMFEMCouplingPlan",
    "ArlequinWeightProfile",
    "GranularMaserPlan",
    "GranularMaserState",
    "WedgeGhostImagesResult",
    "WedgePeriodicBoundaryPlan",
    "WedgePeriodicWrapResult",
]
