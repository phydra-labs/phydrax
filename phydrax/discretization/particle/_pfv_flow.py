#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pure-JAX differentiable Pore Finite Volume (PFV) hydro-mechanical solver.

Implements the Chareyre et al. (2012) Pore Finite Volume method on deterministic
Laguerre triangulation epochs (``PFVTopologyEpoch``), including:

- exact van Oosterom--Strackee (1983) solid angles and pore volume with smooth
  overlapping-sphere lens correction and exact ``jax.jvp`` volumetric strain
  rate ``dV_pore / dt``;
- Laguerre weighted circumcenters via ``phydrax.linalg.solve_small_linear``,
  Poiseuille/Hagen--Poiseuille throat conductances, and bitwise-symmetric SPD
  matrix-free operator ``PFVConductanceOperator``;
- exact work-dual grain pressure forces ``F_grain = (dV_pore / dx)^T p`` via
  reverse-mode VJP, plus viscous throat drag;
- implicit-differentiated SPD pressure solves via ``phydrax.linalg.solve``
  (``ConjugateGradient``, ``PCG`` with Jacobi preconditioning, or
  ``DenseCholesky``) under ``DifferentiationPolicy("mathematical")``;
- composable extensions:
  1. ``DFNFlowExtension`` (cubic-law broken-bond hydraulic fracturing);
  2. ``PFVThermalCouplingPlan`` (PFV-THM advection-conduction, Hertzian solid
     conduction, Nusselt grain-fluid convection, and thermal expansion with an
     exact total thermal energy conservation ledger);
  3. ``TwoPhaseMSPCapillaryPlan`` (Mayer--Stowe--Princen entry pressures,
     invasion percolation front advance, and interfacial capillary forces).
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

import phydrax.linalg as la

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import (
    Bool,
    checked,
    Dim,
    Float,
    Float64,
    Identifier,
    Int32,
    parse,
    Scalar,
    Size,
)
from ._bond import DEMBondState, PreparedFixedBondGraph
from ._pfv_topology import PFVCellDim, PFVGrainDim, PFVTopologyEpoch


PFVSolverKind: TypeAlias = Literal["cg", "pcg", "dense_cholesky"]


class PFVBondDim(Dim):
    """Number of DEM bonds mapped onto a PFV topology epoch."""


# Local vertex indices for the 4 outward-oriented facets of a positive tet.
_FACET_A: tuple[int, int, int, int] = (1, 0, 0, 0)
_FACET_B: tuple[int, int, int, int] = (2, 3, 1, 2)
_FACET_C: tuple[int, int, int, int] = (3, 2, 3, 1)

# 6 tetrahedron edges (u, v) and their opposite face indices (w, z).
_TET_EDGE_U: tuple[int, ...] = (0, 0, 0, 1, 1, 2)
_TET_EDGE_V: tuple[int, ...] = (1, 2, 3, 2, 3, 3)
_TET_EDGE_OPP_W: tuple[int, ...] = (2, 1, 1, 0, 0, 0)
_TET_EDGE_OPP_Z: tuple[int, ...] = (3, 3, 2, 3, 2, 1)

# 3 local vertex pairs forming the 3 edges of each triangle facet (a, b, c).
_TRI_EDGE_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 0))


# ------------------------------------------------------------------ safe math


def _safe_sqrt(value: Array, /) -> Array:
    """Double-where square root with zero derivative at non-positive values."""
    positive = value > 0.0
    safe_val = jnp.where(positive, value, jnp.ones_like(value))
    return jnp.where(positive, jnp.sqrt(safe_val), jnp.zeros_like(value))


def _safe_norm(vector: Array, /) -> Array:
    return _safe_sqrt(jnp.sum(vector * vector, axis=-1))


def _validate_positions_radii_jax(
    epoch: PFVTopologyEpoch,
    positions: ArrayLike,
    radii: ArrayLike,
    /,
) -> tuple[Array, Array]:
    pos = jnp.asarray(positions)
    rad = jnp.asarray(radii)
    if not jnp.issubdtype(pos.dtype, jnp.floating):
        pos = pos.astype(jnp.float64)
    dtype = pos.dtype
    rad = rad.astype(dtype)
    if pos.shape != (epoch.grain_count, 3):
        raise ValueError(
            f"positions must have shape ({epoch.grain_count}, 3); got {pos.shape}."
        )
    if rad.shape != (epoch.grain_count,):
        raise ValueError(
            f"radii must have shape ({epoch.grain_count},); got {rad.shape}."
        )
    return pos, rad


def _tet_vertices_and_radii(
    epoch: PFVTopologyEpoch,
    positions: Array,
    radii: Array,
    /,
) -> tuple[Array, Array]:
    dtype = positions.dtype
    p = positions[epoch.tetrahedra] + epoch.vertex_shifts.astype(dtype)
    r = radii[epoch.tetrahedra]
    return p, r


def _tet_face_normals_and_areas(p: Array, /) -> tuple[Array, Array, Array, Array]:
    """Return outward unit normals, areas, edge vectors, and corner angles per facet."""
    idx_a = jnp.asarray(_FACET_A, dtype=jnp.int32)
    idx_b = jnp.asarray(_FACET_B, dtype=jnp.int32)
    idx_c = jnp.asarray(_FACET_C, dtype=jnp.int32)
    pa = p[:, idx_a, :]
    pb = p[:, idx_b, :]
    pc = p[:, idx_c, :]
    e_ab = pb - pa
    e_ac = pc - pa
    e_bc = pc - pb
    cross_n = jnp.cross(e_ab, e_ac)
    two_area = _safe_norm(cross_n)
    safe_two = jnp.where(two_area > 0.0, two_area, jnp.ones_like(two_area))
    normals = cross_n / safe_two[..., None]
    areas = 0.5 * two_area
    theta_a = jnp.arctan2(two_area, jnp.sum(e_ab * e_ac, axis=-1))
    theta_b = jnp.arctan2(two_area, jnp.sum((-e_ab) * e_bc, axis=-1))
    theta_c = jnp.arctan2(two_area, jnp.sum((-e_ac) * (-e_bc), axis=-1))
    angles = jnp.stack((theta_a, theta_b, theta_c), axis=-1)
    edge_lengths = jnp.stack(
        (_safe_norm(e_ab), _safe_norm(e_bc), _safe_norm(e_ac)), axis=-1
    )
    return normals, areas, angles, edge_lengths


def _circle_pair_half_lens_and_arc(
    ru: Array, rv: Array, d: Array, /
) -> tuple[Array, Array]:
    """2D half-lens overlap area and buried solid arc on the interior side of edge (u, v)."""
    zero = jnp.zeros_like(d)
    one = jnp.ones_like(d)
    r_sum = ru + rv
    r_diff = ru - rv
    active = (d < r_sum) & (d > jnp.abs(r_diff)) & (d > zero)
    heron_sq = (r_sum + d) * (r_sum - d) * (d + r_diff) * (d - r_diff)
    heron = _safe_sqrt(jnp.where(active, heron_sq, zero))
    cos_num_u = jnp.where(active, d * d + ru * ru - rv * rv, one)
    cos_num_v = jnp.where(active, d * d + rv * rv - ru * ru, one)
    alpha_u = jnp.where(active, jnp.arctan2(heron, cos_num_u), zero)
    alpha_v = jnp.where(active, jnp.arctan2(heron, cos_num_v), zero)
    half_lens = jnp.where(
        active,
        0.5 * (ru * ru * alpha_u + rv * rv * alpha_v) - 0.25 * heron,
        zero,
    )
    buried_arc = jnp.where(active, ru * alpha_u + rv * alpha_v, zero)
    return jnp.maximum(half_lens, zero), jnp.maximum(buried_arc, zero)


def _facet_fluid_area_and_perimeter(
    p: Array, r: Array, /
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Evaluate facet normals, triangle area, fluid area, and wetted perimeter with 2D overlap."""
    normals, area_tri, angles, edge_lengths = _tet_face_normals_and_areas(p)
    idx_a = jnp.asarray(_FACET_A, dtype=jnp.int32)
    idx_b = jnp.asarray(_FACET_B, dtype=jnp.int32)
    idx_c = jnp.asarray(_FACET_C, dtype=jnp.int32)
    ra = r[:, idx_a]
    rb = r[:, idx_b]
    rc = r[:, idx_c]

    area_solid_raw = 0.5 * (
        angles[..., 0] * ra * ra + angles[..., 1] * rb * rb + angles[..., 2] * rc * rc
    )
    perim_raw = angles[..., 0] * ra + angles[..., 1] * rb + angles[..., 2] * rc

    a0, p0 = _circle_pair_half_lens_and_arc(ra, rb, edge_lengths[..., 0])
    a1, p1 = _circle_pair_half_lens_and_arc(rb, rc, edge_lengths[..., 1])
    a2, p2 = _circle_pair_half_lens_and_arc(rc, ra, edge_lengths[..., 2])

    zero = jnp.zeros_like(area_tri)
    area_solid = jnp.maximum(area_solid_raw - (a0 + a1 + a2), zero)
    area_fluid = jnp.maximum(area_tri - area_solid, zero)
    wetted_perimeter = jnp.maximum(perim_raw - (p0 + p1 + p2), zero)
    return normals, area_tri, angles, edge_lengths, area_fluid, wetted_perimeter


def _van_oosterom_strackee(p: Array, abs_6v: Array, /) -> Array:
    """Exact van Oosterom--Strackee (1983) solid angles at all 4 vertices of each tet."""
    idx_a = jnp.asarray(_FACET_A, dtype=jnp.int32)
    idx_b = jnp.asarray(_FACET_B, dtype=jnp.int32)
    idx_c = jnp.asarray(_FACET_C, dtype=jnp.int32)
    a = p[:, idx_a, :] - p
    b = p[:, idx_b, :] - p
    c = p[:, idx_c, :] - p
    la = _safe_norm(a)
    lb = _safe_norm(b)
    lc = _safe_norm(c)
    ab = jnp.sum(a * b, axis=-1)
    bc = jnp.sum(b * c, axis=-1)
    ca = jnp.sum(c * a, axis=-1)
    denom = la * lb * lc + ab * lc + bc * la + ca * lb
    return 2.0 * jnp.arctan2(abs_6v[:, None], denom)


def _edge_lens_overlap_volume(p: Array, r: Array, normals: Array, /) -> Array:
    """Smooth pairwise spherical-lens solid overlap volume inside each tetrahedron."""
    u = jnp.asarray(_TET_EDGE_U, dtype=jnp.int32)
    v = jnp.asarray(_TET_EDGE_V, dtype=jnp.int32)
    w = jnp.asarray(_TET_EDGE_OPP_W, dtype=jnp.int32)
    z = jnp.asarray(_TET_EDGE_OPP_Z, dtype=jnp.int32)

    d = _safe_norm(p[:, v, :] - p[:, u, :])
    ru = r[:, u]
    rv = r[:, v]
    r_sum = ru + rv
    r_diff = ru - rv
    overlap = jnp.maximum(r_sum - d, jnp.zeros_like(d))
    active = (overlap > 0.0) & (d > jnp.abs(r_diff))
    d_safe = jnp.where(active, d, jnp.ones_like(d))
    poly = jnp.maximum(
        d_safe * d_safe + 2.0 * d_safe * r_sum - 3.0 * r_diff * r_diff,
        jnp.zeros_like(d),
    )
    lens_vol = jnp.where(
        active,
        (jnp.pi / 12.0) * overlap * overlap * poly / d_safe,
        jnp.zeros_like(d),
    )

    nw = normals[:, w, :]
    nz = normals[:, z, :]
    dihedral = jnp.arctan2(_safe_norm(jnp.cross(nw, nz)), -jnp.sum(nw * nz, axis=-1))
    return jnp.sum((dihedral / (2.0 * jnp.pi)) * lens_vol, axis=-1)


def _pore_volume_components(
    epoch: PFVTopologyEpoch,
    positions: Array,
    radii: Array,
    min_pore_volume_fraction: float,
    /,
) -> tuple[Array, Array, Array, Array]:
    p, r = _tet_vertices_and_radii(epoch, positions, radii)
    e1 = p[:, 1, :] - p[:, 0, :]
    e2 = p[:, 2, :] - p[:, 0, :]
    e3 = p[:, 3, :] - p[:, 0, :]
    signed_6v = jnp.sum(e1 * jnp.cross(e2, e3), axis=-1)
    abs_6v = jnp.where(signed_6v >= 0.0, signed_6v, -signed_6v)
    tet_volume = abs_6v / 6.0
    solid_angles = _van_oosterom_strackee(p, abs_6v)
    normals, _, _, _ = _tet_face_normals_and_areas(p)
    raw_solid = jnp.sum((solid_angles / 3.0) * (r * r * r), axis=-1)
    overlap_solid = _edge_lens_overlap_volume(p, r, normals)
    solid_volume = jnp.maximum(raw_solid - overlap_solid, jnp.zeros_like(raw_solid))
    pore_floor = jnp.asarray(min_pore_volume_fraction, dtype=positions.dtype) * tet_volume
    pore_volume = jnp.maximum(tet_volume - solid_volume, pore_floor)
    return tet_volume, solid_angles, solid_volume, pore_volume


def _pore_volumes_only(
    epoch: PFVTopologyEpoch,
    positions: Array,
    radii: Array,
    min_pore_volume_fraction: float,
    /,
) -> Array:
    _, _, _, pore_volume = _pore_volume_components(
        epoch, positions, radii, min_pore_volume_fraction
    )
    return pore_volume


def _weighted_circumcenters(p: Array, r: Array, /) -> tuple[Array, Array]:
    """Laguerre weighted circumcenters via batched 3x3 Phydrax small linear solve."""
    d1 = p[:, 1, :] - p[:, 0, :]
    d2 = p[:, 2, :] - p[:, 0, :]
    d3 = p[:, 3, :] - p[:, 0, :]
    matrix = 2.0 * jnp.stack((d1, d2, d3), axis=-2)
    r0_sq = r[:, 0] * r[:, 0]
    rhs = jnp.stack(
        (
            jnp.sum(d1 * d1, axis=-1) + r0_sq - r[:, 1] * r[:, 1],
            jnp.sum(d2 * d2, axis=-1) + r0_sq - r[:, 2] * r[:, 2],
            jnp.sum(d3 * d3, axis=-1) + r0_sq - r[:, 3] * r[:, 3],
        ),
        axis=-1,
    )
    solve_res = la.solve_small_linear(la.SmallLinearSolvePlan(3), matrix, rhs)
    centroid = jnp.mean(p, axis=1)
    center = jnp.where(
        solve_res.successful[:, None],
        p[:, 0, :] + solve_res.value,
        centroid,
    )
    return center, solve_res.successful


def _symmetrize_interior_facets(epoch: PFVTopologyEpoch, values: Array, /) -> Array:
    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    safe_loc = jnp.maximum(epoch.facet_neighbor_local_index, 0)
    partner = values[safe_nbr, safe_loc]
    return jnp.where(has_nbr, 0.5 * (values + partner), values)


# ------------------------------------------------------------------ core plans


def _require_positive_float(value: float, name: str, /) -> float:
    out = float(value)
    if not (math.isfinite(out) and out > 0.0):
        raise ValueError(f"{name} must be finite and positive.")
    return out


def _require_nonnegative_float(value: float, name: str, /) -> float:
    out = float(value)
    if not (math.isfinite(out) and out >= 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return out


def _require_positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer.")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be positive.")
    return out


@final
class PFVFlowPlan(StrictModule, NonTrainableState):
    """Configuration for differentiable Pore Finite Volume flow solves."""

    fluid_viscosity: float = eqx.field(static=True)
    conductance_factor: float = eqx.field(static=True)
    fluid_bulk_modulus: float | None = eqx.field(static=True)
    solver: PFVSolverKind = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    min_pore_volume_fraction: float = eqx.field(static=True)
    min_throat_length_fraction: float = eqx.field(static=True)
    include_viscous_drag: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        fluid_viscosity: float = 1.0e-3,
        conductance_factor: float = 0.125,
        fluid_bulk_modulus: float | None = None,
        solver: PFVSolverKind = "pcg",
        relative_tolerance: float = 1.0e-11,
        absolute_tolerance: float = 1.0e-13,
        max_steps: int = 500,
        min_pore_volume_fraction: float = 1.0e-6,
        min_throat_length_fraction: float = 0.05,
        include_viscous_drag: bool = True,
        plan_id: str | None = None,
    ) -> None:
        mu = _require_positive_float(fluid_viscosity, "fluid_viscosity")
        alpha = _require_positive_float(conductance_factor, "conductance_factor")
        rel_tol = _require_positive_float(relative_tolerance, "relative_tolerance")
        abs_tol = _require_nonnegative_float(absolute_tolerance, "absolute_tolerance")
        min_vol = _require_positive_float(
            min_pore_volume_fraction, "min_pore_volume_fraction"
        )
        if min_vol >= 1.0:
            raise ValueError("min_pore_volume_fraction must lie in (0, 1).")
        min_len = _require_positive_float(
            min_throat_length_fraction, "min_throat_length_fraction"
        )
        bulk = (
            None
            if fluid_bulk_modulus is None
            else _require_positive_float(fluid_bulk_modulus, "fluid_bulk_modulus")
        )
        steps = _require_positive_int(max_steps, "max_steps")
        solver_ = parse(solver, PFVSolverKind, "solver")
        self.fluid_viscosity = mu
        self.conductance_factor = alpha
        self.fluid_bulk_modulus = bulk
        self.solver = solver_
        self.relative_tolerance = rel_tol
        self.absolute_tolerance = abs_tol
        self.max_steps = steps
        self.min_pore_volume_fraction = min_vol
        self.min_throat_length_fraction = min_len
        self.include_viscous_drag = bool(include_viscous_drag)
        generated = canonical_fingerprint(
            {
                "kind": "pfv-flow-plan",
                "fluid_viscosity": mu,
                "conductance_factor": alpha,
                "fluid_bulk_modulus": bulk,
                "solver": solver_,
                "relative_tolerance": rel_tol,
                "absolute_tolerance": abs_tol,
                "max_steps": steps,
                "min_pore_volume_fraction": min_vol,
                "min_throat_length_fraction": min_len,
                "include_viscous_drag": bool(include_viscous_drag),
            }
        )
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be non-empty.")


@final
class PFVBoundaryConditions(StrictModule):
    """Per-face Dirichlet/Neumann and periodic macro-gradient boundary data."""

    __strict_contract__ = True

    face_is_dirichlet: Bool[Literal[6]]
    face_pressure: Float[Literal[6]]
    face_normal_flux: Float[Literal[6]]
    macro_pressure_gradient: Float[Literal[3]]
    reference_pressure: Float[Scalar]

    @classmethod
    def darcy_pressure_drop(
        cls,
        axis: int,
        inlet_pressure: ArrayLike,
        outlet_pressure: ArrayLike,
        /,
        *,
        dtype: DTypeLike = jnp.float64,
    ) -> PFVBoundaryConditions:
        """Dirichlet pressure drop along axis 0 (x), 1 (y), or 2 (z); no-flow sides."""
        if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
            raise TypeError("axis must be an integer in {0, 1, 2}.")
        axis_i = int(axis)
        if axis_i not in (0, 1, 2):
            raise ValueError("axis must be 0 (x), 1 (y), or 2 (z).")
        face_dir = np.zeros((6,), dtype=np.bool_)
        face_dir[2 * axis_i] = True
        face_dir[2 * axis_i + 1] = True
        pressures = jnp.zeros((6,), dtype=dtype)
        pressures = pressures.at[2 * axis_i].set(jnp.asarray(inlet_pressure, dtype=dtype))
        pressures = pressures.at[2 * axis_i + 1].set(
            jnp.asarray(outlet_pressure, dtype=dtype)
        )
        return cls(
            jnp.asarray(face_dir, dtype=jnp.bool_),
            pressures,
            jnp.zeros((6,), dtype=dtype),
            jnp.zeros((3,), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
        )

    @classmethod
    def periodic_gradient(
        cls,
        gradient: ArrayLike,
        /,
        *,
        reference_pressure: ArrayLike = 0.0,
        dtype: DTypeLike = jnp.float64,
    ) -> PFVBoundaryConditions:
        """Periodic flow driven by a macroscopic 3D pressure gradient."""
        grad = jnp.asarray(gradient, dtype=dtype)
        if grad.shape != (3,):
            raise ValueError("gradient must have shape (3,).")
        return cls(
            jnp.zeros((6,), dtype=jnp.bool_),
            jnp.zeros((6,), dtype=dtype),
            jnp.zeros((6,), dtype=dtype),
            grad,
            jnp.asarray(reference_pressure, dtype=dtype).reshape(()),
        )

    @classmethod
    def undrained(cls, *, dtype: DTypeLike = jnp.float64) -> PFVBoundaryConditions:
        """All 6 exterior faces impermeable (zero flux)."""
        return cls(
            jnp.zeros((6,), dtype=jnp.bool_),
            jnp.zeros((6,), dtype=dtype),
            jnp.zeros((6,), dtype=dtype),
            jnp.zeros((3,), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
        )


@final
class PFVGeometryState(StrictModule):
    """Differentiable pore and throat geometry evaluated on one topology epoch."""

    __strict_contract__ = True

    tet_volume: Float[PFVCellDim]
    solid_angles: Float[PFVCellDim, Literal[4]]
    solid_volume: Float[PFVCellDim]
    pore_volume: Float[PFVCellDim]
    pore_volume_rate: Float[PFVCellDim]
    circumcenter: Float[PFVCellDim, Literal[3]]
    facet_triangle_area: Float[PFVCellDim, Literal[4]]
    facet_fluid_area: Float[PFVCellDim, Literal[4]]
    facet_wetted_perimeter: Float[PFVCellDim, Literal[4]]
    facet_hydraulic_radius: Float[PFVCellDim, Literal[4]]
    facet_length: Float[PFVCellDim, Literal[4]]
    facet_conductance: Float[PFVCellDim, Literal[4]]
    facet_normal: Float[PFVCellDim, Literal[4], Literal[3]]
    grain_fluid_surface_area: Float[PFVGrainDim]
    circumcenter_solve_successful: Bool[PFVCellDim]


@final
class PFVConductanceOperator(la.AbstractLinearOperator):
    """Matrix-free symmetric positive-definite PFV conductance operator."""

    facet_neighbors: Array
    neighbor_conductance: Array
    diagonal: Array
    mean_gauge_weight: Array

    def __init__(
        self,
        facet_neighbors: Array,
        neighbor_conductance: Array,
        diagonal: Array,
        mean_gauge_weight: Array,
        /,
        *,
        operator_id: str,
    ) -> None:
        cell_count = diagonal.shape[0]
        space = la.ArraySpace((cell_count,), dtype=diagonal.dtype)
        self.source = space
        self.target = space
        self.properties = la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        )
        self.capabilities = la.OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=True,
            diagonal_assembly=True,
        )
        self.batch_shape = ()
        self.operator_id = operator_id
        self.facet_neighbors = facet_neighbors
        self.neighbor_conductance = neighbor_conductance
        self.diagonal = diagonal
        self.mean_gauge_weight = mean_gauge_weight

    def mv(self, vector: ArrayLike, /) -> Array:
        v = self.source.validate(vector)
        safe_nbr = jnp.maximum(self.facet_neighbors, 0)
        off_diag = jnp.sum(self.neighbor_conductance * v[safe_nbr], axis=-1)
        return self.diagonal * v - off_diag + self.mean_gauge_weight * jnp.mean(v)

    def transpose_mv(self, vector: ArrayLike, /) -> Array:
        return self.mv(vector)

    def adjoint_mv(self, vector: ArrayLike, /) -> Array:
        return self.mv(vector)

    def _assemble_diagonal(self, /) -> Array:
        cell_count = self.diagonal.shape[0]
        row_idx = jnp.arange(cell_count, dtype=jnp.int32)[:, None]
        self_term = jnp.sum(
            jnp.where(
                self.facet_neighbors == row_idx,
                self.neighbor_conductance,
                jnp.zeros_like(self.neighbor_conductance),
            ),
            axis=-1,
        )
        return self.diagonal - self_term + self.mean_gauge_weight / cell_count

    def _materialize(self, /) -> Array:
        cell_count = self.diagonal.shape[0]
        dtype = self.diagonal.dtype
        matrix = jnp.diag(self.diagonal)
        rows = jnp.broadcast_to(
            jnp.arange(cell_count, dtype=jnp.int32)[:, None],
            self.facet_neighbors.shape,
        )
        safe_nbr = jnp.maximum(self.facet_neighbors, 0)
        matrix = matrix.at[rows, safe_nbr].add(-self.neighbor_conductance)
        gauge = self.mean_gauge_weight / jnp.asarray(cell_count, dtype=dtype)
        return matrix + gauge


@final
class PFVFlowResult(StrictModule):
    """Solved pore pressures, throat fluxes, work-dual grain forces, and evidence."""

    __strict_contract__ = True

    pressure: Float[PFVCellDim]
    facet_flux: Float[PFVCellDim, Literal[4]]
    boundary_face_flux: Float[Literal[6]]
    grain_pressure_force: Float[PFVGrainDim, Literal[3]]
    grain_viscous_force: Float[PFVGrainDim, Literal[3]]
    grain_total_force: Float[PFVGrainDim, Literal[3]]
    geometry: PFVGeometryState
    total_conductance: Float[PFVCellDim, Literal[4]]
    residual_norm: Float[Scalar]
    linear_iterations: Int32[Scalar]
    successful: Bool[Scalar]


# ------------------------------------------------------------------ core eval


@checked
def evaluate_pfv_geometry(
    epoch: PFVTopologyEpoch,
    positions: ArrayLike,
    radii: ArrayLike,
    plan: PFVFlowPlan,
    /,
    *,
    velocities: ArrayLike | None = None,
) -> PFVGeometryState:
    """Evaluate differentiable pore volumes, strain rates, and throat conductances."""
    pos, rad = _validate_positions_radii_jax(epoch, positions, radii)
    dtype = pos.dtype

    tet_volume, solid_angles, solid_volume, pore_volume_direct = _pore_volume_components(
        epoch, pos, rad, plan.min_pore_volume_fraction
    )
    if velocities is None:
        pore_volume = pore_volume_direct
        pore_volume_rate = jnp.zeros_like(pore_volume)
    else:
        vel = jnp.asarray(velocities, dtype=dtype)
        if vel.shape != pos.shape:
            raise ValueError(f"velocities must have shape {pos.shape}; got {vel.shape}.")

        def _vol_fn(x: Array) -> Array:
            return _pore_volumes_only(epoch, x, rad, plan.min_pore_volume_fraction)

        pore_volume, pore_volume_rate = jax.jvp(_vol_fn, (pos,), (vel,))

    p, r = _tet_vertices_and_radii(epoch, pos, rad)
    circumcenter, center_ok = _weighted_circumcenters(p, r)
    normals, area_tri, _, _, area_fluid, wetted_perimeter = (
        _facet_fluid_area_and_perimeter(p, r)
    )

    idx_a = jnp.asarray(_FACET_A, dtype=jnp.int32)
    idx_b = jnp.asarray(_FACET_B, dtype=jnp.int32)
    idx_c = jnp.asarray(_FACET_C, dtype=jnp.int32)
    ra = r[:, idx_a]
    rb = r[:, idx_b]
    rc = r[:, idx_c]

    eps_p = jnp.asarray(1.0e-30, dtype=dtype)
    hydraulic_radius = 2.0 * area_fluid / jnp.maximum(wetted_perimeter, eps_p)

    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    nbr_center = circumcenter[safe_nbr] + epoch.periodic_facet_shift.astype(dtype)
    dist_interior = _safe_norm(circumcenter[:, None, :] - nbr_center)
    facet_center = (p[:, idx_a, :] + p[:, idx_b, :] + p[:, idx_c, :]) / 3.0
    dist_boundary = _safe_norm(circumcenter[:, None, :] - facet_center)
    l_min = (
        jnp.asarray(plan.min_throat_length_fraction, dtype=dtype) * (ra + rb + rc) / 3.0
    )
    length = jnp.maximum(jnp.where(has_nbr, dist_interior, dist_boundary), l_min)

    mu = jnp.asarray(plan.fluid_viscosity, dtype=dtype)
    alpha_k = jnp.asarray(plan.conductance_factor, dtype=dtype)
    conductance_raw = (
        alpha_k * area_fluid * hydraulic_radius * hydraulic_radius / (mu * length)
    )
    conductance = _symmetrize_interior_facets(epoch, conductance_raw)

    grain_area = jnp.zeros((epoch.grain_count,), dtype=dtype)
    grain_area = grain_area.at[epoch.tetrahedra].add(solid_angles * r * r)

    return PFVGeometryState(
        tet_volume,
        solid_angles,
        solid_volume,
        pore_volume,
        pore_volume_rate,
        circumcenter,
        area_tri,
        area_fluid,
        wetted_perimeter,
        hydraulic_radius,
        length,
        conductance,
        normals,
        grain_area,
        center_ok,
    )


@checked
def compute_grain_pressure_forces(
    epoch: PFVTopologyEpoch,
    positions: ArrayLike,
    radii: ArrayLike,
    pressure: ArrayLike,
    /,
    *,
    min_pore_volume_fraction: float = 1.0e-6,
) -> Array:
    """Exact work-dual pressure force ``F_grain = (dV_pore / dx)^T p`` via VJP."""
    pos, rad = _validate_positions_radii_jax(epoch, positions, radii)
    p_vec = jnp.asarray(pressure, dtype=pos.dtype)
    if p_vec.shape != (epoch.cell_count,):
        raise ValueError(
            f"pressure must have shape ({epoch.cell_count},); got {p_vec.shape}."
        )

    def _vol_fn(x: Array) -> Array:
        return _pore_volumes_only(epoch, x, rad, min_pore_volume_fraction)

    _, vjp_fn = jax.vjp(_vol_fn, pos)
    (grain_force,) = vjp_fn(p_vec)
    return grain_force


def _compute_viscous_grain_forces(
    epoch: PFVTopologyEpoch,
    positions: Array,
    radii: Array,
    geometry: PFVGeometryState,
    pressure: Array,
    boundary_conditions: PFVBoundaryConditions,
    /,
) -> Array:
    """Viscous shear drag exerted by throat pressure drops on the 3 throat grains."""
    dtype = positions.dtype
    p_tet, r_tet = _tet_vertices_and_radii(epoch, positions, radii)
    _, _, angles, _ = _tet_face_normals_and_areas(p_tet)
    idx_a = jnp.asarray(_FACET_A, dtype=jnp.int32)
    idx_b = jnp.asarray(_FACET_B, dtype=jnp.int32)
    idx_c = jnp.asarray(_FACET_C, dtype=jnp.int32)
    arcs = jnp.stack(
        (
            angles[..., 0] * r_tet[:, idx_a],
            angles[..., 1] * r_tet[:, idx_b],
            angles[..., 2] * r_tet[:, idx_c],
        ),
        axis=-1,
    )
    arc_sum = jnp.maximum(
        jnp.sum(arcs, axis=-1, keepdims=True), jnp.asarray(1.0e-30, dtype=dtype)
    )
    weights = arcs / arc_sum

    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    grad_shift = jnp.sum(
        epoch.periodic_facet_shift.astype(dtype)
        * boundary_conditions.macro_pressure_gradient.astype(dtype)[None, None, :],
        axis=-1,
    )
    dp_interior = 0.5 * (pressure[:, None] - pressure[safe_nbr] - grad_shift)

    is_bdry = epoch.boundary_face_id >= 0
    safe_face = jnp.maximum(epoch.boundary_face_id, 0)
    is_dir = is_bdry & boundary_conditions.face_is_dirichlet[safe_face]
    p_face = boundary_conditions.face_pressure.astype(dtype)[safe_face]
    dp_bdry = jnp.where(is_dir, pressure[:, None] - p_face, jnp.zeros_like(dp_interior))
    dp_eff = jnp.where(has_nbr, dp_interior, dp_bdry)

    facet_drag = (geometry.facet_fluid_area * dp_eff)[..., None] * geometry.facet_normal
    grain_drag = weights[..., None] * facet_drag[:, :, None, :]
    forces = jnp.zeros((epoch.grain_count, 3), dtype=dtype)
    return forces.at[epoch.facet_grain_triples].add(grain_drag)


def _linear_solve_policy(plan: PFVFlowPlan, /) -> la.LinearSolvePolicy:
    tolerance = la.TolerancePolicy(
        relative=plan.relative_tolerance,
        absolute=plan.absolute_tolerance,
        max_steps=plan.max_steps,
    )
    diff = la.DifferentiationPolicy("mathematical")
    failure = la.FailurePolicy("status")

    match plan.solver:
        case "cg":
            return la.LinearSolvePolicy(
                la.ConjugateGradient(),
                tolerance=tolerance,
                differentiation=diff,
                derivative_solve=la.LinearDerivativeSolvePolicy(
                    relative_tolerance=plan.relative_tolerance,
                    absolute_tolerance=plan.absolute_tolerance,
                    maximum_steps=plan.max_steps,
                    route="krylov",
                ),
                failure=failure,
            )
        case "pcg":
            return la.LinearSolvePolicy(
                la.PCG(),
                tolerance=tolerance,
                preconditioning=la.PreconditioningPolicy(
                    la.JacobiPreconditionerBuilder()
                ),
                differentiation=diff,
                derivative_solve=la.LinearDerivativeSolvePolicy(
                    relative_tolerance=plan.relative_tolerance,
                    absolute_tolerance=plan.absolute_tolerance,
                    maximum_steps=plan.max_steps,
                    route="krylov",
                ),
                failure=failure,
            )
        case "dense_cholesky":
            return la.LinearSolvePolicy(
                la.DenseCholesky(),
                tolerance=tolerance,
                differentiation=diff,
                derivative_solve=la.LinearDerivativeSolvePolicy(
                    relative_tolerance=plan.relative_tolerance,
                    absolute_tolerance=plan.absolute_tolerance,
                    route="primal-factors",
                ),
                failure=failure,
            )
        case _:
            assert_never(plan.solver)


def _assemble_storage_term(
    plan: PFVFlowPlan,
    pore_volume: Array,
    previous_pressure: ArrayLike | None,
    dt: ArrayLike | None,
    /,
) -> tuple[Array, Array]:
    dtype = pore_volume.dtype
    if plan.fluid_bulk_modulus is None:
        zeros = jnp.zeros_like(pore_volume)
        return zeros, zeros
    if dt is None:
        raise ValueError("Compressible PFV solve requires a positive dt.")
    dt_arr = jnp.asarray(dt, dtype=dtype).reshape(())
    bulk = jnp.asarray(plan.fluid_bulk_modulus, dtype=dtype)
    storage = pore_volume / (bulk * dt_arr)
    p_prev = (
        jnp.zeros_like(pore_volume)
        if previous_pressure is None
        else jnp.asarray(previous_pressure, dtype=dtype)
    )
    if p_prev.shape != pore_volume.shape:
        raise ValueError(
            f"previous_pressure must have shape {pore_volume.shape}; got {p_prev.shape}."
        )
    return storage, p_prev


@checked
def solve_pfv_pressure(
    epoch: PFVTopologyEpoch,
    positions: ArrayLike,
    radii: ArrayLike,
    plan: PFVFlowPlan,
    boundary_conditions: PFVBoundaryConditions,
    /,
    *,
    velocities: ArrayLike | None = None,
    previous_pressure: ArrayLike | None = None,
    dt: ArrayLike | None = None,
    volumetric_source: ArrayLike | None = None,
    extra_conductance: ArrayLike | None = None,
) -> PFVFlowResult:
    """Solve the SPD PFV pore-pressure system with exact implicit differentiation."""
    pos, rad = _validate_positions_radii_jax(epoch, positions, radii)
    dtype = pos.dtype
    geometry = evaluate_pfv_geometry(epoch, pos, rad, plan, velocities=velocities)

    if extra_conductance is None:
        total_k = geometry.facet_conductance
    else:
        k_extra = jnp.asarray(extra_conductance, dtype=dtype)
        if k_extra.shape != (epoch.cell_count, 4):
            raise ValueError(
                f"extra_conductance must have shape ({epoch.cell_count}, 4)."
            )
        total_k = geometry.facet_conductance + _symmetrize_interior_facets(epoch, k_extra)

    has_nbr = epoch.facet_neighbors >= 0
    is_bdry = epoch.boundary_face_id >= 0
    safe_face = jnp.maximum(epoch.boundary_face_id, 0)
    is_dir = is_bdry & boundary_conditions.face_is_dirichlet[safe_face]
    is_neu = is_bdry & ~is_dir

    neighbor_k = jnp.where(has_nbr, total_k, jnp.zeros_like(total_k))
    dirichlet_k = jnp.where(is_dir, total_k, jnp.zeros_like(total_k))
    storage, p_prev = _assemble_storage_term(
        plan, geometry.pore_volume, previous_pressure, dt
    )
    diagonal = jnp.sum(neighbor_k + dirichlet_k, axis=-1) + storage

    if plan.fluid_bulk_modulus is None:
        has_any_dir = jnp.any(is_dir)
        mean_diag = jnp.maximum(jnp.mean(diagonal), jnp.asarray(1.0e-12, dtype=dtype))
        mean_gauge = jnp.where(has_any_dir, jnp.asarray(0.0, dtype=dtype), mean_diag)
    else:
        mean_gauge = jnp.asarray(0.0, dtype=dtype)

    grad_shift = jnp.sum(
        epoch.periodic_facet_shift.astype(dtype)
        * boundary_conditions.macro_pressure_gradient.astype(dtype)[None, None, :],
        axis=-1,
    )
    p_face = boundary_conditions.face_pressure.astype(dtype)[safe_face]
    neu_flux = jnp.where(
        is_neu,
        boundary_conditions.face_normal_flux.astype(dtype)[safe_face]
        * geometry.facet_fluid_area,
        jnp.zeros_like(total_k),
    )
    rhs = (
        storage * p_prev
        + jnp.sum(neighbor_k * grad_shift + dirichlet_k * p_face - neu_flux, axis=-1)
        + mean_gauge * boundary_conditions.reference_pressure.astype(dtype)
        - geometry.pore_volume_rate
    )
    if volumetric_source is not None:
        src = jnp.asarray(volumetric_source, dtype=dtype)
        if src.shape != (epoch.cell_count,):
            raise ValueError(
                f"volumetric_source must have shape ({epoch.cell_count},); got {src.shape}."
            )
        rhs = rhs + src

    operator_id = canonical_fingerprint(
        {
            "kind": "pfv-conductance-operator",
            "epoch_id": epoch.epoch_id,
            "plan_id": plan.plan_id,
            "dtype": str(dtype),
        }
    )
    operator = PFVConductanceOperator(
        epoch.facet_neighbors,
        neighbor_k,
        diagonal,
        mean_gauge,
        operator_id=operator_id,
    )
    solve_res = la.solve(
        la.LinearSystem(operator),
        rhs,
        policy=_linear_solve_policy(plan),
    )
    pressure = jnp.asarray(solve_res.value, dtype=dtype)

    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    flux_interior = neighbor_k * (pressure[:, None] - pressure[safe_nbr] - grad_shift)
    flux_dirichlet = dirichlet_k * (pressure[:, None] - p_face)
    facet_flux = jnp.where(
        has_nbr, flux_interior, jnp.where(is_dir, flux_dirichlet, neu_flux)
    )

    boundary_face_flux = jnp.zeros((6,), dtype=dtype)
    boundary_face_flux = boundary_face_flux.at[safe_face].add(
        jnp.where(is_bdry, facet_flux, jnp.zeros_like(facet_flux))
    )

    grain_pressure_force = compute_grain_pressure_forces(
        epoch,
        pos,
        rad,
        pressure,
        min_pore_volume_fraction=plan.min_pore_volume_fraction,
    )
    grain_viscous_force = _compute_viscous_grain_forces(
        epoch, pos, rad, geometry, pressure, boundary_conditions
    )
    grain_total_force = (
        grain_pressure_force + grain_viscous_force
        if plan.include_viscous_drag
        else grain_pressure_force
    )

    residual_norm = jnp.asarray(solve_res.diagnostics.residual_norm, dtype=dtype).reshape(
        ()
    )
    iterations = jnp.asarray(solve_res.diagnostics.iterations, dtype=jnp.int32).reshape(
        ()
    )
    successful = (
        jnp.asarray(solve_res.successful, dtype=jnp.bool_).reshape(())
        & jnp.all(jnp.isfinite(pressure))
        & jnp.all(jnp.isfinite(grain_total_force))
    )
    return PFVFlowResult(
        pressure,
        facet_flux,
        boundary_face_flux,
        grain_pressure_force,
        grain_viscous_force,
        grain_total_force,
        geometry,
        total_k,
        residual_norm,
        iterations,
        successful,
    )


# ----------------------------------------------- Extension 1: DFN fracturing


@final
class DFNFlowExtension(StrictModule, NonTrainableState):
    """Parallel-plate cubic-law fracture conductance extension for broken DEM bonds."""

    fracture_conductance_factor: float = eqx.field(static=True)
    min_aperture: float = eqx.field(static=True)
    extension_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        fracture_conductance_factor: float = 1.0,
        min_aperture: float = 0.0,
        extension_id: str | None = None,
    ) -> None:
        alpha = float(fracture_conductance_factor)
        aperture = float(min_aperture)
        if not (math.isfinite(alpha) and alpha > 0.0):
            raise ValueError("fracture_conductance_factor must be finite and positive.")
        if not (math.isfinite(aperture) and aperture >= 0.0):
            raise ValueError("min_aperture must be finite and non-negative.")
        self.fracture_conductance_factor = alpha
        self.min_aperture = aperture
        generated = canonical_fingerprint(
            {
                "kind": "pfv-dfn-flow-extension",
                "fracture_conductance_factor": alpha,
                "min_aperture": aperture,
            }
        )
        self.extension_id = generated if extension_id is None else str(extension_id)
        if not self.extension_id:
            raise ValueError("extension_id must be non-empty.")


@final
class DFNFacetBondMap(StrictModule, NonTrainableState):
    """Fixed-shape index map from PFV facet triangle edges to DEM bond indices."""

    __strict_contract__ = True

    facet_edge_bond_index: Int32[PFVCellDim, Literal[4], Literal[3]]
    left_indices: Int32[PFVBondDim]
    right_indices: Int32[PFVBondDim]
    bond_shifts: Float64[PFVBondDim, Literal[3]]
    cell_count: Size[PFVCellDim] = eqx.field(static=True)
    bond_count: Size[PFVBondDim] = eqx.field(static=True)
    epoch_id: Identifier = eqx.field(static=True)

    @classmethod
    @checked
    def from_bond_graph(
        cls,
        epoch: PFVTopologyEpoch,
        bonds: PreparedFixedBondGraph,
        /,
        *,
        bond_shifts: ArrayLike | None = None,
    ) -> DFNFacetBondMap:
        """Bind a ``PreparedFixedBondGraph`` onto one PFV topology epoch."""
        return build_dfn_facet_bond_map(
            epoch, bonds.left_indices, bonds.right_indices, bond_shifts=bond_shifts
        )


def _quantize_shift(delta: np.ndarray, /) -> tuple[int, int, int]:
    return (
        int(round(float(delta[0]) * 1.0e9)),
        int(round(float(delta[1]) * 1.0e9)),
        int(round(float(delta[2]) * 1.0e9)),
    )


def _build_bond_lookup_tables(
    epoch: PFVTopologyEpoch,
    left_i32: np.ndarray,
    right_i32: np.ndarray,
    bond_shifts: ArrayLike | None,
    /,
) -> tuple[
    dict[tuple[int, int], int],
    dict[tuple[int, int, tuple[int, int, int]], int] | None,
    np.ndarray,
    np.ndarray,
]:
    bond_count = left_i32.shape[0]
    explicit_shifts: np.ndarray | None = None
    if bond_shifts is not None:
        explicit_shifts = np.asarray(bond_shifts, dtype=np.float64)
        if explicit_shifts.shape != (bond_count, 3) or not np.all(
            np.isfinite(explicit_shifts)
        ):
            raise ValueError(f"bond_shifts must be finite with shape ({bond_count}, 3).")

    pair_to_bond: dict[tuple[int, int], int] = {}
    shifted_to_bond: dict[tuple[int, int, tuple[int, int, int]], int] | None = (
        {} if explicit_shifts is not None else None
    )
    for b_idx in range(bond_count):
        u, v = int(left_i32[b_idx]), int(right_i32[b_idx])
        if u < 0 or v < 0 or u >= epoch.grain_count or v >= epoch.grain_count or u == v:
            raise ValueError(
                "Bond endpoint indices must be distinct valid grain indices."
            )
        key = (u, v) if u < v else (v, u)
        pair_to_bond[key] = b_idx
        if shifted_to_bond is not None and explicit_shifts is not None:
            s_vec = explicit_shifts[b_idx]
            shifted_to_bond[(u, v, _quantize_shift(s_vec))] = b_idx
            shifted_to_bond[(v, u, _quantize_shift(-s_vec))] = b_idx

    if explicit_shifts is not None:
        return (
            pair_to_bond,
            shifted_to_bond,
            explicit_shifts,
            np.ones((bond_count,), dtype=np.bool_),
        )

    derived_shifts = np.zeros((bond_count, 3), dtype=np.float64)
    shift_seen = np.zeros((bond_count,), dtype=np.bool_)
    edge_pairs = np.asarray(epoch.edge_pairs, dtype=np.int32)
    edge_shifts = np.asarray(epoch.edge_shifts, dtype=np.float64)
    for e_idx in range(edge_pairs.shape[0]):
        eu, ev = int(edge_pairs[e_idx, 0]), int(edge_pairs[e_idx, 1])
        b_idx = pair_to_bond.get((eu, ev) if eu < ev else (ev, eu), -1)
        if b_idx >= 0 and not shift_seen[b_idx]:
            delta = edge_shifts[e_idx]
            derived_shifts[b_idx] = delta if int(left_i32[b_idx]) == eu else -delta
            shift_seen[b_idx] = True
    return pair_to_bond, None, derived_shifts, shift_seen


@checked
def build_dfn_facet_bond_map(
    epoch: PFVTopologyEpoch,
    left_indices: ArrayLike,
    right_indices: ArrayLike,
    /,
    *,
    bond_shifts: ArrayLike | None = None,
) -> DFNFacetBondMap:
    """Map DEM bond grain pairs (with periodic shifts) onto PFV facet triangle edges."""
    left = np.asarray(left_indices)
    right = np.asarray(right_indices)
    if left.ndim != 1 or right.shape != left.shape:
        raise ValueError("left_indices and right_indices must be matching 1D arrays.")
    if not (
        np.issubdtype(left.dtype, np.integer) and np.issubdtype(right.dtype, np.integer)
    ):
        raise TypeError("Bond endpoint indices must be integers.")
    left_i32 = left.astype(np.int32)
    right_i32 = right.astype(np.int32)
    bond_count = left_i32.shape[0]

    pair_to_bond, shifted_to_bond, shifts_f64, shift_seen = _build_bond_lookup_tables(
        epoch, left_i32, right_i32, bond_shifts
    )
    tets = np.asarray(epoch.tetrahedra, dtype=np.int32)
    vshifts = np.asarray(epoch.vertex_shifts, dtype=np.float64)
    facet_verts = tuple(zip(_FACET_A, _FACET_B, _FACET_C, strict=True))
    mapping = np.full((epoch.cell_count, 4, 3), -1, dtype=np.int32)
    for ti in range(epoch.cell_count):
        tet = tets[ti]
        vs = vshifts[ti]
        for k in range(4):
            fverts = facet_verts[k]
            for e_idx, (i0, i1) in enumerate(_TRI_EDGE_PAIRS):
                va, vb = fverts[i0], fverts[i1]
                u, v = int(tet[va]), int(tet[vb])
                delta_uv = vs[vb] - vs[va]
                if shifted_to_bond is not None:
                    bond_idx = shifted_to_bond.get((u, v, _quantize_shift(delta_uv)), -1)
                else:
                    bond_idx = pair_to_bond.get((u, v) if u < v else (v, u), -1)
                    if bond_idx >= 0 and not shift_seen[bond_idx]:
                        shifts_f64[bond_idx] = (
                            delta_uv if int(left_i32[bond_idx]) == u else -delta_uv
                        )
                        shift_seen[bond_idx] = True
                mapping[ti, k, e_idx] = bond_idx

    return DFNFacetBondMap(
        jnp.asarray(mapping, dtype=jnp.int32),
        jnp.asarray(left_i32, dtype=jnp.int32),
        jnp.asarray(right_i32, dtype=jnp.int32),
        jnp.asarray(shifts_f64, dtype=jnp.float64),
        epoch.cell_count,
        bond_count,
        epoch.epoch_id,
    )


def crack_aperture_from_positions(
    left_indices: ArrayLike,
    right_indices: ArrayLike,
    positions: ArrayLike,
    radii: ArrayLike,
    /,
    *,
    rest_gap: ArrayLike = 0.0,
    bond_shifts: ArrayLike | None = None,
) -> Array:
    """Compute geometric crack aperture ``max(||x_r + shift - x_l|| - (R_l + R_r + gap), 0)``."""
    pos = jnp.asarray(positions)
    rad = jnp.asarray(radii, dtype=pos.dtype)
    left = jnp.asarray(left_indices, dtype=jnp.int32)
    right = jnp.asarray(right_indices, dtype=jnp.int32)
    disp = pos[right] - pos[left]
    if bond_shifts is not None:
        shifts = jnp.asarray(bond_shifts, dtype=pos.dtype)
        if shifts.shape != disp.shape:
            raise ValueError(
                f"bond_shifts must have shape {disp.shape}; got {shifts.shape}."
            )
        disp = disp + shifts
    dist = _safe_norm(disp)
    gap = jnp.asarray(rest_gap, dtype=pos.dtype)
    return jnp.maximum(dist - (rad[left] + rad[right] + gap), jnp.zeros_like(dist))


@checked
def evaluate_dfn_fracture_conductance(
    extension: DFNFlowExtension,
    bond_map: DFNFacetBondMap,
    epoch: PFVTopologyEpoch,
    geometry: PFVGeometryState,
    positions: ArrayLike,
    broken_mask: ArrayLike,
    crack_aperture: ArrayLike,
    /,
    *,
    fluid_viscosity: ArrayLike,
) -> Array:
    """Evaluate cubic-law fracture conductance ``alpha_f * w * a^3 / (12 mu l_ij)``."""
    if bond_map.epoch_id != epoch.epoch_id:
        raise ValueError("DFNFacetBondMap epoch_id does not match PFVTopologyEpoch.")
    pos = jnp.asarray(positions)
    dtype = pos.dtype
    broken = jnp.asarray(broken_mask, dtype=jnp.bool_)
    aperture = jnp.asarray(crack_aperture, dtype=dtype)
    if broken.shape != (bond_map.bond_count,) or aperture.shape != (bond_map.bond_count,):
        raise ValueError(
            f"broken_mask and crack_aperture must have shape ({bond_map.bond_count},)."
        )
    if bond_map.bond_count == 0:
        return jnp.zeros((epoch.cell_count, 4), dtype=dtype)

    p = pos[epoch.tetrahedra] + epoch.vertex_shifts.astype(dtype)
    _, area_tri, _, edge_lengths = _tet_face_normals_and_areas(p)
    eps_l = jnp.asarray(1.0e-30, dtype=dtype)
    w_facet = 2.0 * area_tri[..., None] / jnp.maximum(edge_lengths, eps_l)

    bond_idx = bond_map.facet_edge_bond_index
    safe_idx = jnp.maximum(bond_idx, 0)
    active = (bond_idx >= 0) & broken[safe_idx]
    min_a = jnp.asarray(extension.min_aperture, dtype=dtype)
    eff_aperture = jnp.where(
        active,
        jnp.maximum(aperture[safe_idx], min_a),
        jnp.zeros(bond_idx.shape, dtype=dtype),
    )

    alpha_f = jnp.asarray(extension.fracture_conductance_factor, dtype=dtype)
    mu = jnp.asarray(fluid_viscosity, dtype=dtype)
    denom = 12.0 * mu * geometry.facet_length[..., None]
    k_per_edge = alpha_f * w_facet * (eff_aperture * eff_aperture * eff_aperture) / denom
    k_frac = jnp.sum(k_per_edge, axis=-1)
    return _symmetrize_interior_facets(epoch, k_frac)


@checked
def evaluate_dfn_from_bond_state(
    extension: DFNFlowExtension,
    bond_map: DFNFacetBondMap,
    epoch: PFVTopologyEpoch,
    geometry: PFVGeometryState,
    positions: ArrayLike,
    radii: ArrayLike,
    bond_state: DEMBondState,
    /,
    *,
    fluid_viscosity: ArrayLike,
    crack_aperture: ArrayLike | None = None,
) -> Array:
    """Evaluate DFN fracture conductance directly from a ``DEMBondState``."""
    broken = ~jnp.asarray(bond_state.intact, dtype=jnp.bool_)
    aperture = (
        crack_aperture_from_positions(
            bond_map.left_indices,
            bond_map.right_indices,
            positions,
            radii,
            bond_shifts=bond_map.bond_shifts,
        )
        if crack_aperture is None
        else crack_aperture
    )
    return evaluate_dfn_fracture_conductance(
        extension,
        bond_map,
        epoch,
        geometry,
        positions,
        broken,
        aperture,
        fluid_viscosity=fluid_viscosity,
    )


# ----------------------------------------- Extension 2: PFV-THM thermal model


def _resolve_convection_parameters(
    nusselt_number: float | None,
    convective_htc: float | None,
    /,
) -> tuple[float | None, float | None]:
    if nusselt_number is not None and convective_htc is not None:
        raise ValueError("Specify at most one of nusselt_number or convective_htc.")
    if nusselt_number is not None:
        return _require_nonnegative_float(nusselt_number, "nusselt_number"), None
    if convective_htc is not None:
        return None, _require_nonnegative_float(convective_htc, "convective_htc")
    return 2.0, None


@final
class PFVThermalCouplingPlan(StrictModule, NonTrainableState):
    """Parameters for conservative PFV Thermo-Hydro-Mechanical (THM) coupling."""

    fluid_density: float = eqx.field(static=True)
    fluid_specific_heat: float = eqx.field(static=True)
    fluid_thermal_conductivity: float = eqx.field(static=True)
    fluid_thermal_expansion: float = eqx.field(static=True)
    solid_density: float = eqx.field(static=True)
    solid_specific_heat: float = eqx.field(static=True)
    solid_thermal_conductivity: float = eqx.field(static=True)
    solid_linear_thermal_expansion: float = eqx.field(static=True)
    nusselt_number: float | None = eqx.field(static=True)
    convective_htc: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        fluid_density: float = 1000.0,
        fluid_specific_heat: float = 4184.0,
        fluid_thermal_conductivity: float = 0.6,
        fluid_thermal_expansion: float = 2.0e-4,
        solid_density: float = 2650.0,
        solid_specific_heat: float = 800.0,
        solid_thermal_conductivity: float = 3.0,
        solid_linear_thermal_expansion: float = 1.0e-5,
        nusselt_number: float | None = None,
        convective_htc: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        self.fluid_density = _require_positive_float(fluid_density, "fluid_density")
        self.fluid_specific_heat = _require_positive_float(
            fluid_specific_heat, "fluid_specific_heat"
        )
        self.fluid_thermal_conductivity = _require_nonnegative_float(
            fluid_thermal_conductivity, "fluid_thermal_conductivity"
        )
        self.fluid_thermal_expansion = _require_nonnegative_float(
            fluid_thermal_expansion, "fluid_thermal_expansion"
        )
        self.solid_density = _require_positive_float(solid_density, "solid_density")
        self.solid_specific_heat = _require_positive_float(
            solid_specific_heat, "solid_specific_heat"
        )
        self.solid_thermal_conductivity = _require_nonnegative_float(
            solid_thermal_conductivity, "solid_thermal_conductivity"
        )
        self.solid_linear_thermal_expansion = _require_nonnegative_float(
            solid_linear_thermal_expansion, "solid_linear_thermal_expansion"
        )
        nu, htc = _resolve_convection_parameters(nusselt_number, convective_htc)
        self.nusselt_number = nu
        self.convective_htc = htc
        generated = canonical_fingerprint(
            {
                "kind": "pfv-thermal-coupling-plan",
                "fluid_density": self.fluid_density,
                "fluid_specific_heat": self.fluid_specific_heat,
                "fluid_thermal_conductivity": self.fluid_thermal_conductivity,
                "fluid_thermal_expansion": self.fluid_thermal_expansion,
                "solid_density": self.solid_density,
                "solid_specific_heat": self.solid_specific_heat,
                "solid_thermal_conductivity": self.solid_thermal_conductivity,
                "solid_linear_thermal_expansion": self.solid_linear_thermal_expansion,
                "nusselt_number": nu,
                "convective_htc": htc,
            }
        )
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be non-empty.")


@final
class PFVThermalState(StrictModule):
    """Pore-fluid and solid-grain temperature fields."""

    __strict_contract__ = True

    fluid_temperature: Float[PFVCellDim]
    grain_temperature: Float[PFVGrainDim]


@final
class PFVThermalStepResult(StrictModule):
    """Updated thermal state, expansion sources, and exact energy conservation ledger."""

    __strict_contract__ = True

    state: PFVThermalState
    fluid_heat_rate: Float[PFVCellDim]
    grain_heat_rate: Float[PFVGrainDim]
    fluid_thermal_volume_source: Float[PFVCellDim]
    solid_thermal_volume_source: Float[PFVCellDim]
    total_thermal_volume_source: Float[PFVCellDim]
    grain_radius_increment: Float[PFVGrainDim]
    updated_radii: Float[PFVGrainDim]
    initial_total_energy: Float[Scalar]
    final_total_energy: Float[Scalar]
    boundary_energy_out: Float[Scalar]
    energy_conservation_error: Float[Scalar]


def _fluid_to_fluid_heat_rates(
    plan: PFVThermalCouplingPlan,
    epoch: PFVTopologyEpoch,
    geometry: PFVGeometryState,
    facet_flux: Array,
    t_fluid: Array,
    boundary_fluid_temperature: ArrayLike | None,
    /,
) -> tuple[Array, Array]:
    """Conservative upwind advection + Fourier conduction across all pore throats."""
    dtype = t_fluid.dtype
    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    t_self = t_fluid[:, None]
    t_nbr = t_fluid[safe_nbr]

    rho_cp = jnp.asarray(plan.fluid_density * plan.fluid_specific_heat, dtype=dtype)
    k_th_f = jnp.asarray(plan.fluid_thermal_conductivity, dtype=dtype)

    t_upwind_int = jnp.where(facet_flux >= 0.0, t_self, t_nbr)
    q_adv_out_int = jnp.where(
        has_nbr, rho_cp * facet_flux * t_upwind_int, jnp.zeros_like(facet_flux)
    )
    q_cond_in_int = jnp.where(
        has_nbr,
        k_th_f * geometry.facet_fluid_area / geometry.facet_length * (t_nbr - t_self),
        jnp.zeros_like(facet_flux),
    )

    is_bdry = epoch.boundary_face_id >= 0
    safe_face = jnp.maximum(epoch.boundary_face_id, 0)
    if boundary_fluid_temperature is None:
        t_bdry = t_self
    else:
        t_face_arr = jnp.asarray(boundary_fluid_temperature, dtype=dtype)
        if t_face_arr.shape != (6,):
            raise ValueError("boundary_fluid_temperature must have shape (6,).")
        t_bdry = t_face_arr[safe_face]

    t_upwind_bdry = jnp.where(facet_flux >= 0.0, t_self, t_bdry)
    q_bdry_out = jnp.where(
        is_bdry,
        rho_cp * facet_flux * t_upwind_bdry
        + k_th_f * geometry.facet_fluid_area / geometry.facet_length * (t_self - t_bdry),
        jnp.zeros_like(facet_flux),
    )
    fluid_rate = jnp.sum(q_cond_in_int - q_adv_out_int - q_bdry_out, axis=-1)
    total_bdry_out = jnp.sum(q_bdry_out)
    return fluid_rate, total_bdry_out


def _hertzian_contact_conduction(
    plan: PFVThermalCouplingPlan,
    epoch: PFVTopologyEpoch,
    positions: Array,
    radii: Array,
    t_grain: Array,
    contact_left: ArrayLike | None,
    contact_right: ArrayLike | None,
    contact_radius: ArrayLike | None,
    /,
) -> Array:
    """Pairwise Hertzian solid-solid conduction ``2 k_s a_contact (T_b - T_a)``."""
    dtype = t_grain.dtype
    if (contact_left is None) != (contact_right is None):
        raise ValueError("contact_left and contact_right must be provided together.")
    if contact_left is None:
        left = epoch.edge_pairs[:, 0]
        right = epoch.edge_pairs[:, 1]
        shifts = epoch.edge_shifts.astype(dtype)
    else:
        left = jnp.asarray(contact_left, dtype=jnp.int32)
        right = jnp.asarray(contact_right, dtype=jnp.int32)
        if left.ndim != 1 or right.shape != left.shape:
            raise ValueError("contact_left and contact_right must be matching 1D arrays.")
        shifts = jnp.zeros((left.shape[0], 3), dtype=dtype)

    if left.shape[0] == 0:
        return jnp.zeros_like(t_grain)

    if contact_radius is None:
        dist = _safe_norm(positions[right] + shifts - positions[left])
        rl = radii[left]
        rr = radii[right]
        overlap = jnp.maximum(rl + rr - dist, jnp.zeros_like(dist))
        r_eff = (rl * rr) / jnp.maximum(rl + rr, jnp.asarray(1.0e-30, dtype=dtype))
        a_contact = _safe_sqrt(r_eff * overlap)
    else:
        a_contact = jnp.asarray(contact_radius, dtype=dtype)
        if a_contact.shape != left.shape:
            raise ValueError("contact_radius must match contact pair shape.")

    k_s = jnp.asarray(plan.solid_thermal_conductivity, dtype=dtype)
    q_to_left = 2.0 * k_s * a_contact * (t_grain[right] - t_grain[left])
    rates = jnp.zeros_like(t_grain)
    rates = rates.at[left].add(q_to_left)
    rates = rates.at[right].add(-q_to_left)
    return rates


@checked
def step_pfv_thermal(
    plan: PFVThermalCouplingPlan,
    epoch: PFVTopologyEpoch,
    geometry: PFVGeometryState,
    flow_result: PFVFlowResult,
    thermal_state: PFVThermalState,
    positions: ArrayLike,
    radii: ArrayLike,
    dt: ArrayLike,
    /,
    *,
    contact_left: ArrayLike | None = None,
    contact_right: ArrayLike | None = None,
    contact_radius: ArrayLike | None = None,
    boundary_fluid_temperature: ArrayLike | None = None,
) -> PFVThermalStepResult:
    """Advance coupled fluid/grain temperatures by ``dt`` with exact energy ledger."""
    pos, rad = _validate_positions_radii_jax(epoch, positions, radii)
    dtype = pos.dtype
    dt_arr = jnp.asarray(dt, dtype=dtype).reshape(())
    t_fluid = thermal_state.fluid_temperature.astype(dtype)
    t_grain = thermal_state.grain_temperature.astype(dtype)

    fluid_ff_rate, bdry_rate_out = _fluid_to_fluid_heat_rates(
        plan,
        epoch,
        geometry,
        flow_result.facet_flux.astype(dtype),
        t_fluid,
        boundary_fluid_temperature,
    )
    grain_ss_rate = _hertzian_contact_conduction(
        plan,
        epoch,
        pos,
        rad,
        t_grain,
        contact_left,
        contact_right,
        contact_radius,
    )

    # Exact pairwise convective exchange h_conv * A_sf * (T_fluid - T_grain).
    if plan.convective_htc is not None:
        h_grain = jnp.full((epoch.grain_count,), plan.convective_htc, dtype=dtype)
    else:
        nu = 2.0 if plan.nusselt_number is None else plan.nusselt_number
        h_grain = jnp.asarray(
            nu * plan.fluid_thermal_conductivity, dtype=dtype
        ) / jnp.maximum(2.0 * rad, jnp.asarray(1.0e-30, dtype=dtype))
    r_tet = rad[epoch.tetrahedra]
    a_sf_local = geometry.solid_angles.astype(dtype) * r_tet * r_tet
    h_local = h_grain[epoch.tetrahedra]
    t_grain_local = t_grain[epoch.tetrahedra]
    q_conv_f_to_g = h_local * a_sf_local * (t_fluid[:, None] - t_grain_local)

    fluid_heat_rate = fluid_ff_rate - jnp.sum(q_conv_f_to_g, axis=-1)
    grain_heat_rate = grain_ss_rate.at[epoch.tetrahedra].add(q_conv_f_to_g)

    cap_fluid = jnp.asarray(
        plan.fluid_density * plan.fluid_specific_heat, dtype=dtype
    ) * geometry.pore_volume.astype(dtype)
    cap_grain = (
        jnp.asarray(plan.solid_density * plan.solid_specific_heat, dtype=dtype)
        * (4.0 * jnp.pi / 3.0)
        * (rad * rad * rad)
    )
    eps_c = jnp.asarray(1.0e-30, dtype=dtype)
    d_t_fluid = dt_arr * fluid_heat_rate / jnp.maximum(cap_fluid, eps_c)
    d_t_grain = dt_arr * grain_heat_rate / jnp.maximum(cap_grain, eps_c)
    new_t_fluid = t_fluid + d_t_fluid
    new_t_grain = t_grain + d_t_grain

    initial_energy = jnp.sum(cap_fluid * t_fluid) + jnp.sum(cap_grain * t_grain)
    final_energy = jnp.sum(cap_fluid * new_t_fluid) + jnp.sum(cap_grain * new_t_grain)
    boundary_energy_out = dt_arr * bdry_rate_out
    conservation_error = (final_energy - initial_energy) + boundary_energy_out

    # Thermal expansion: dR = alpha_s * R * dT_s and dV_f = beta_f * V_pore * dT_f.
    alpha_s = jnp.asarray(plan.solid_linear_thermal_expansion, dtype=dtype)
    beta_f = jnp.asarray(plan.fluid_thermal_expansion, dtype=dtype)
    d_r = alpha_s * rad * d_t_grain
    updated_radii = rad + d_r

    safe_dt = jnp.where(dt_arr > 0.0, dt_arr, jnp.ones_like(dt_arr))
    fluid_th_source = jnp.where(
        dt_arr > 0.0,
        beta_f * geometry.pore_volume.astype(dtype) * d_t_fluid / safe_dt,
        jnp.zeros_like(t_fluid),
    )
    solid_th_source = jnp.where(
        dt_arr > 0.0,
        jnp.sum(a_sf_local * d_r[epoch.tetrahedra], axis=-1) / safe_dt,
        jnp.zeros_like(t_fluid),
    )
    total_th_source = fluid_th_source + solid_th_source

    return PFVThermalStepResult(
        PFVThermalState(new_t_fluid, new_t_grain),
        fluid_heat_rate,
        grain_heat_rate,
        fluid_th_source,
        solid_th_source,
        total_th_source,
        d_r,
        updated_radii,
        initial_energy,
        final_energy,
        boundary_energy_out,
        conservation_error,
    )


# ----------------------------------------- Extension 3: Two-Phase MS-P model


@final
class TwoPhaseMSPCapillaryPlan(StrictModule, NonTrainableState):
    """Mayer--Stowe--Princen (MS-P) two-phase capillary drainage configuration."""

    surface_tension: float = eqx.field(static=True)
    contact_angle: float = eqx.field(static=True)
    gap_perimeter_factor: float = eqx.field(static=True)
    min_throat_area: float = eqx.field(static=True)
    min_pore_volume_fraction: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        surface_tension: float = 0.0728,
        contact_angle: float = 0.0,
        gap_perimeter_factor: float = 1.0,
        min_throat_area: float = 1.0e-18,
        min_pore_volume_fraction: float = 1.0e-6,
        plan_id: str | None = None,
    ) -> None:
        gamma = float(surface_tension)
        theta = float(contact_angle)
        gap_f = float(gap_perimeter_factor)
        min_a = float(min_throat_area)
        min_v = float(min_pore_volume_fraction)
        if not (math.isfinite(gamma) and gamma > 0.0):
            raise ValueError("surface_tension must be finite and positive.")
        if not (math.isfinite(theta) and 0.0 <= theta < 0.5 * math.pi):
            raise ValueError("contact_angle must lie in [0, pi/2) radians.")
        if not (math.isfinite(gap_f) and 0.0 <= gap_f <= 1.0):
            raise ValueError("gap_perimeter_factor must lie in [0, 1].")
        if not (math.isfinite(min_a) and min_a > 0.0):
            raise ValueError("min_throat_area must be finite and positive.")
        if not (math.isfinite(min_v) and 0.0 < min_v < 1.0):
            raise ValueError("min_pore_volume_fraction must lie in (0, 1).")

        self.surface_tension = gamma
        self.contact_angle = theta
        self.gap_perimeter_factor = gap_f
        self.min_throat_area = min_a
        self.min_pore_volume_fraction = min_v
        generated = canonical_fingerprint(
            {
                "kind": "pfv-two-phase-msp-capillary-plan",
                "surface_tension": gamma,
                "contact_angle": theta,
                "gap_perimeter_factor": gap_f,
                "min_throat_area": min_a,
                "min_pore_volume_fraction": min_v,
            }
        )
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be non-empty.")


@final
class PFVInvasionState(StrictModule):
    """Two-phase wetting/non-wetting occupancy, entry pressures, and capillary forces."""

    __strict_contract__ = True

    invaded_mask: Bool[PFVCellDim]
    entry_pressure: Float[PFVCellDim, Literal[4]]
    interface_facet_mask: Bool[PFVCellDim, Literal[4]]
    capillary_grain_force: Float[PFVGrainDim, Literal[3]]
    nonwetting_saturation: Float[Scalar]
    invasion_steps: Int32[Scalar]


@checked
def compute_msp_entry_pressures(
    plan: TwoPhaseMSPCapillaryPlan,
    epoch: PFVTopologyEpoch,
    geometry: PFVGeometryState,
    positions: ArrayLike,
    radii: ArrayLike,
    /,
) -> Array:
    """Compute Mayer--Stowe--Princen capillary entry pressure ``gamma * P_eff / A_eff``."""
    pos, rad = _validate_positions_radii_jax(epoch, positions, radii)
    dtype = pos.dtype
    p, r = _tet_vertices_and_radii(epoch, pos, rad)
    _, _, _, edge_lengths = _tet_face_normals_and_areas(p)

    idx_a = jnp.asarray(_FACET_A, dtype=jnp.int32)
    idx_b = jnp.asarray(_FACET_B, dtype=jnp.int32)
    idx_c = jnp.asarray(_FACET_C, dtype=jnp.int32)
    ra = r[:, idx_a]
    rb = r[:, idx_b]
    rc = r[:, idx_c]
    gap_ab = jnp.maximum(edge_lengths[..., 0] - (ra + rb), jnp.zeros_like(ra))
    gap_bc = jnp.maximum(edge_lengths[..., 1] - (rb + rc), jnp.zeros_like(rb))
    gap_ca = jnp.maximum(edge_lengths[..., 2] - (rc + ra), jnp.zeros_like(rc))
    gap_perimeter = gap_ab + gap_bc + gap_ca

    cos_theta = jnp.asarray(math.cos(plan.contact_angle), dtype=dtype)
    gap_factor = jnp.asarray(plan.gap_perimeter_factor, dtype=dtype)
    gamma = jnp.asarray(plan.surface_tension, dtype=dtype)

    p_eff = (
        geometry.facet_wetted_perimeter.astype(dtype) * cos_theta
        + gap_factor * gap_perimeter
    )
    a_eff = geometry.facet_fluid_area.astype(dtype)
    open_mask = a_eff > jnp.asarray(plan.min_throat_area, dtype=dtype)
    safe_area = jnp.where(open_mask, a_eff, jnp.ones_like(a_eff))
    p_entry_raw = jnp.where(
        open_mask,
        gamma * p_eff / safe_area,
        jnp.full_like(a_eff, jnp.inf),
    )
    return _symmetrize_interior_facets(epoch, p_entry_raw)


def _wetting_connected_to_outlet(
    epoch: PFVTopologyEpoch,
    invaded: Array,
    outlet_face_mask: Array,
    max_iters: int,
    /,
) -> Array:
    is_bdry = epoch.boundary_face_id >= 0
    safe_face = jnp.maximum(epoch.boundary_face_id, 0)
    touches_outlet = jnp.any(is_bdry & outlet_face_mask[safe_face], axis=-1)
    reachable0 = (~invaded) & touches_outlet
    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)

    def cond_fn(carry: tuple[Array, Array, Array]) -> Array:
        _, changed, step = carry
        return changed & (step < max_iters)

    def body_fn(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        reach, _, step = carry
        nbr_reach = jnp.any(has_nbr & reach[safe_nbr], axis=-1)
        next_reach = reach | ((~invaded) & nbr_reach)
        changed = jnp.any(next_reach != reach)
        return next_reach, changed, step + jnp.asarray(1, dtype=jnp.int32)

    final_reach, _, _ = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (reachable0, jnp.asarray(True, dtype=jnp.bool_), jnp.asarray(0, dtype=jnp.int32)),
    )
    return final_reach


def _compute_capillary_grain_forces(
    plan: TwoPhaseMSPCapillaryPlan,
    epoch: PFVTopologyEpoch,
    positions: Array,
    radii: Array,
    invaded: Array,
    interface_mask: Array,
    capillary_pressure: Array,
    /,
) -> Array:
    """Variational capillary grain forces ``F = -grad_x E_cap(x)`` obeying Newton's 3rd law.

    Differentiates the exact two-phase interfacial Gibbs free energy:
        E_cap(x) = -p_c sum_{c in inv} V_pore,c(x)
                   + gamma sum_{f in iface} A_fluid,f(x)
                   + gamma cos(theta) sum_{c in inv} A_solid,c(x).
    Every term is strictly translation- and rotation-invariant, so net force
    and net torque on any isolated invaded cluster vanish identically.
    """
    dtype = positions.dtype
    gamma = jnp.asarray(plan.surface_tension, dtype=dtype)
    cos_t = jnp.asarray(math.cos(plan.contact_angle), dtype=dtype)
    inv_f = invaded.astype(dtype)
    iface_f = interface_mask.astype(dtype)

    def _capillary_free_energy(x: Array) -> Array:
        _, solid_angles, _, pore_volume = _pore_volume_components(
            epoch, x, radii, plan.min_pore_volume_fraction
        )
        p_tet, r_tet = _tet_vertices_and_radii(epoch, x, radii)
        _, _, _, _, area_fluid, _ = _facet_fluid_area_and_perimeter(p_tet, r_tet)
        v_nw = jnp.sum(inv_f * pore_volume)
        a_meniscus = jnp.sum(iface_f * area_fluid)
        a_solid_nw = jnp.sum(inv_f * jnp.sum(solid_angles * r_tet * r_tet, axis=-1))
        return (
            -capillary_pressure * v_nw + gamma * a_meniscus + (gamma * cos_t) * a_solid_nw
        )

    return -jax.grad(_capillary_free_energy)(positions)


def _inlet_cell_entry_pressures(
    epoch: PFVTopologyEpoch,
    entry_pressure: Array,
    capillary_pressure: Array,
    inlet_face_mask: ArrayLike | None,
    /,
) -> Array:
    dtype = entry_pressure.dtype
    inf_cells = jnp.full((epoch.cell_count,), jnp.inf, dtype=dtype)
    if inlet_face_mask is None:
        return inf_cells
    inlet_mask = jnp.asarray(inlet_face_mask, dtype=jnp.bool_)
    if inlet_mask.shape != (6,):
        raise ValueError("inlet_face_mask must have shape (6,).")
    is_bdry = epoch.boundary_face_id >= 0
    safe_face = jnp.maximum(epoch.boundary_face_id, 0)
    inlet_hit = is_bdry & inlet_mask[safe_face] & (capillary_pressure > entry_pressure)
    return jnp.min(
        jnp.where(inlet_hit, entry_pressure, jnp.full_like(entry_pressure, jnp.inf)),
        axis=-1,
    )


def _advance_invasion_untrapped(
    epoch: PFVTopologyEpoch,
    invaded0: Array,
    entry_pressure: Array,
    capillary_pressure: Array,
    inlet_cell_entry: Array,
    step_limit: int,
    /,
) -> tuple[Array, Array]:
    invaded_init = invaded0 | (inlet_cell_entry < capillary_pressure)
    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    invadable_throat = has_nbr & (capillary_pressure > entry_pressure)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)

    def cond_fn(carry: tuple[Array, Array, Array]) -> Array:
        _, changed, step = carry
        return changed & (step < step_limit)

    def body_fn(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        inv, _, step = carry
        incoming = jnp.any(invadable_throat & inv[safe_nbr], axis=-1)
        next_inv = inv | incoming
        changed = jnp.any(next_inv != inv)
        return next_inv, changed, step + one_i32

    final_invaded, _, steps_taken = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (
            invaded_init,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )
    return final_invaded, steps_taken


def _advance_invasion_with_trapping(
    epoch: PFVTopologyEpoch,
    invaded0: Array,
    entry_pressure: Array,
    capillary_pressure: Array,
    inlet_cell_entry: Array,
    outlet_face_mask: ArrayLike | None,
    step_limit: int,
    /,
) -> tuple[Array, Array]:
    if outlet_face_mask is None:
        raise ValueError("allow_trapping=True requires outlet_face_mask.")
    outlet_mask = jnp.asarray(outlet_face_mask, dtype=jnp.bool_)
    if outlet_mask.shape != (6,):
        raise ValueError("outlet_face_mask must have shape (6,).")
    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    invadable_throat = has_nbr & (capillary_pressure > entry_pressure)
    inf_facets = jnp.full_like(entry_pressure, jnp.inf)
    inf_cells = jnp.full_like(inlet_cell_entry, jnp.inf)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)

    def cond_fn(carry: tuple[Array, Array, Array]) -> Array:
        _, changed, step = carry
        return changed & (step < step_limit)

    def body_fn(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        inv, _, step = carry
        can_drain = _wetting_connected_to_outlet(epoch, inv, outlet_mask, step_limit)
        nbr_inv = invadable_throat & inv[safe_nbr]
        nbr_entry = jnp.min(jnp.where(nbr_inv, entry_pressure, inf_facets), axis=-1)
        cand_entry = jnp.minimum(inlet_cell_entry, nbr_entry)
        eligible = (~inv) & can_drain & (cand_entry < capillary_pressure)
        has_cand = jnp.any(eligible)
        best_cell = jnp.argmin(jnp.where(eligible, cand_entry, inf_cells))
        next_inv = jnp.where(has_cand, inv.at[best_cell].set(True), inv)
        return next_inv, has_cand, step + jnp.where(has_cand, one_i32, zero_i32)

    final_invaded, _, steps_taken = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (invaded0, jnp.asarray(True, dtype=jnp.bool_), zero_i32),
    )
    return final_invaded, steps_taken


@checked
def advance_capillary_invasion(
    plan: TwoPhaseMSPCapillaryPlan,
    epoch: PFVTopologyEpoch,
    geometry: PFVGeometryState,
    positions: ArrayLike,
    radii: ArrayLike,
    invaded_mask: ArrayLike,
    capillary_pressure: ArrayLike,
    /,
    *,
    inlet_face_mask: ArrayLike | None = None,
    outlet_face_mask: ArrayLike | None = None,
    allow_trapping: bool = False,
    max_steps: int | None = None,
) -> PFVInvasionState:
    """Advance binary invasion percolation front for applied capillary pressure."""
    pos, rad = _validate_positions_radii_jax(epoch, positions, radii)
    dtype = pos.dtype
    invaded0 = jnp.asarray(invaded_mask, dtype=jnp.bool_)
    if invaded0.shape != (epoch.cell_count,):
        raise ValueError(
            f"invaded_mask must have shape ({epoch.cell_count},); got {invaded0.shape}."
        )
    p_c = jnp.asarray(capillary_pressure, dtype=dtype).reshape(())
    entry_pressure = compute_msp_entry_pressures(plan, epoch, geometry, pos, rad)
    step_limit = (
        epoch.cell_count
        if max_steps is None
        else _require_positive_int(max_steps, "max_steps")
    )
    inlet_cell_entry = _inlet_cell_entry_pressures(
        epoch, entry_pressure, p_c, inlet_face_mask
    )
    if allow_trapping:
        final_invaded, steps_taken = _advance_invasion_with_trapping(
            epoch,
            invaded0,
            entry_pressure,
            p_c,
            inlet_cell_entry,
            outlet_face_mask,
            step_limit,
        )
    else:
        final_invaded, steps_taken = _advance_invasion_untrapped(
            epoch, invaded0, entry_pressure, p_c, inlet_cell_entry, step_limit
        )

    has_nbr = epoch.facet_neighbors >= 0
    safe_nbr = jnp.maximum(epoch.facet_neighbors, 0)
    interface_mask = final_invaded[:, None] & has_nbr & (~final_invaded[safe_nbr])
    capillary_force = _compute_capillary_grain_forces(
        plan, epoch, pos, rad, final_invaded, interface_mask, p_c
    )
    total_pore_vol = jnp.maximum(
        jnp.sum(geometry.pore_volume.astype(dtype)), jnp.asarray(1.0e-30, dtype=dtype)
    )
    invaded_pore_vol = jnp.sum(
        jnp.where(
            final_invaded,
            geometry.pore_volume.astype(dtype),
            jnp.zeros_like(geometry.pore_volume),
        )
    )
    saturation = (invaded_pore_vol / total_pore_vol).reshape(())
    return PFVInvasionState(
        final_invaded,
        entry_pressure,
        interface_mask,
        capillary_force,
        saturation,
        steps_taken.reshape(()),
    )


__all__ = [
    "DFNFacetBondMap",
    "DFNFlowExtension",
    "PFVBondDim",
    "PFVBoundaryConditions",
    "PFVConductanceOperator",
    "PFVFlowPlan",
    "PFVFlowResult",
    "PFVGeometryState",
    "PFVInvasionState",
    "PFVSolverKind",
    "PFVThermalCouplingPlan",
    "PFVThermalState",
    "PFVThermalStepResult",
    "TwoPhaseMSPCapillaryPlan",
    "advance_capillary_invasion",
    "build_dfn_facet_bond_map",
    "compute_grain_pressure_forces",
    "compute_msp_entry_pressures",
    "crack_aperture_from_positions",
    "evaluate_dfn_fracture_conductance",
    "evaluate_dfn_from_bond_state",
    "evaluate_pfv_geometry",
    "solve_pfv_pressure",
    "step_pfv_thermal",
]
