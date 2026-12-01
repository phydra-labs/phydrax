#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Yu-Turk particle anisotropy, sparse MC/DC surface extraction, Taubin smoothing, and diffuse particles."""

from __future__ import annotations

from enum import IntEnum
from itertools import product
from math import ceil, isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._admissibility import safe_norm
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...geometry.implicit._discovery import (
    _COMPONENT_COUNT,
    _COMPONENT_OF,
    _CORNER_LOOKUP,
    _CORNER_OFFSETS,
    _CUBE_EDGES,
    _EDGE_AXIS,
    _EDGE_COMPONENT,
    _EDGE_LOWER,
    _INCIDENT_CELL_OFFSETS,
)
from ...geometry.simplicial._mesh import TriangleMesh
from ...linalg import (
    DenseLinearOperator,
    OperatorProperties,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...linalg.eigen import Eigenproblem, self_adjoint_spectrum
from ...typing import checked, parse, PRNGKey
from ..spatial._halo_sparse_blocks import (
    HaloBoundaryMode,
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
    sync_block_halos,
)
from ._pairwise import ParticlePairGeometry, ParticlePairRelation, scatter_pair_sum


type IsosurfaceAlgorithm = Literal["marching-cubes", "dual-contouring"]
type SDFFilterOp = Literal["gaussian-smooth", "morph-grow", "morph-shrink"]
type DiffuseParticleKind = Literal["inactive", "spray", "foam", "bubble"]


class DiffuseParticleRegime(IntEnum):
    """Device-native integer codes for Ihmsen (2012) diffuse fluid particles."""

    INACTIVE = 0
    SPRAY = 1
    FOAM = 2
    BUBBLE = 3


_SELF_ADJOINT_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    evidence={"self_adjoint": "construction"},
)
_QEF_SOLVE_PLAN = SmallLinearSolvePlan(3)
_QEF_REG_SCALES: tuple[float, ...] = (1.0, 10.0, 1.0e2, 1.0e4, 1.0e6)

# Faces of the unit cube in CCW order viewed from outside, matching _discovery.py corners.
_CUBE_FACES_OUTWARD: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1),  # z = 0, normal (0, 0, -1)
    (4, 5, 6, 7),  # z = 1, normal (0, 0, +1)
    (0, 1, 5, 4),  # y = 0, normal (0, -1, 0)
    (3, 7, 6, 2),  # y = 1, normal (0, +1, 0)
    (0, 4, 7, 3),  # x = 0, normal (-1, 0, 0)
    (1, 2, 6, 5),  # x = 1, normal (+1, 0, 0)
)


def _build_mc_case_adjacency(
    inside: list[bool],
    edge_map: dict[tuple[int, int], int],
    /,
) -> dict[int, int]:
    """Build directed crossing-edge adjacency across all 6 faces for one cube case."""
    adjacency: dict[int, int] = {}
    for face in _CUBE_FACES_OUTWARD:
        o2i: list[tuple[int, int]] = []
        i2o: list[tuple[int, int]] = []
        for k in range(4):
            u, v = face[k], face[(k + 1) % 4]
            if (not inside[u]) and inside[v]:
                o2i.append((k, edge_map[(u, v)]))
            elif inside[u] and (not inside[v]):
                i2o.append((k, edge_map[(u, v)]))
        if len(o2i) == 1:
            adjacency[o2i[0][1]] = i2o[0][1]
        elif len(o2i) == 2:
            for k, e_in in o2i:
                u_next, v_next = face[(k + 1) % 4], face[(k + 2) % 4]
                adjacency[e_in] = edge_map[(u_next, v_next)]
    return adjacency


def _trace_mc_cycles(adjacency: dict[int, int], /) -> list[tuple[int, int, int]]:
    """Trace closed directed crossing-edge loops and fan-triangulate each loop."""
    visited: set[int] = set()
    triangles: list[tuple[int, int, int]] = []
    for start_edge in sorted(adjacency):
        if start_edge in visited:
            continue
        cycle: list[int] = []
        current = start_edge
        while current not in visited:
            visited.add(current)
            cycle.append(current)
            current = adjacency[current]
        for j in range(1, len(cycle) - 1):
            triangles.append((cycle[0], cycle[j], cycle[j + 1]))
    return triangles


def _build_watertight_mc_table() -> tuple[np.ndarray, np.ndarray]:
    """Construct the canonical 256-case watertight Marching Cubes triangle table.

    Uses the Montani-Scateni-Scopigno (1994) face disambiguation rule (separating
    inside corners on ambiguous faces), guaranteeing exact opposing half-edges on
    every shared cube face, outward normals, and at most 5 triangles per cube.
    """
    edge_map: dict[tuple[int, int], int] = {}
    for edge_index, (a, b) in enumerate(_CUBE_EDGES):
        ia, ib = int(a), int(b)
        edge_map[(ia, ib)] = edge_index
        edge_map[(ib, ia)] = edge_index

    tri_table = np.full((256, 5, 3), -1, dtype=np.int32)
    tri_count = np.zeros((256,), dtype=np.int32)
    for cfg in range(256):
        inside = [((cfg >> corner) & 1) == 1 for corner in range(8)]
        triangles = _trace_mc_cycles(_build_mc_case_adjacency(inside, edge_map))
        tri_count[cfg] = len(triangles)
        for t_idx, tri in enumerate(triangles):
            tri_table[cfg, t_idx, 0] = tri[0]
            tri_table[cfg, t_idx, 1] = tri[1]
            tri_table[cfg, t_idx, 2] = tri[2]
    return tri_table, tri_count


_MC_TRI_TABLE, _MC_TRI_COUNT = _build_watertight_mc_table()


def _positive_float(value: float, name: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return val


def _nonnegative_float(value: float, name: str, /) -> float:
    val = float(value)
    if not isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return val


def _exact_int(value: int, name: str, /, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


# ---------------------------------------------------------------------------
# Yu & Turk (2013) Particle Anisotropy + Laplacian Position Smoothing
# ---------------------------------------------------------------------------


@final
class YuTurkAnisotropyState(StrictModule):
    """Per-particle smoothed positions, SPD anisotropy tensors ``G_i``, and diagnostics."""

    smoothed_positions: Array
    anisotropy_matrix: Array
    principal_axes: Array
    semi_axes: Array
    determinant: Array
    neighbor_count: Array
    isotropic_fallback: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


@final
class YuTurkAnisotropyPlan(StrictModule, NonTrainableState):
    """Yu & Turk (2013) anisotropic covariance, clamped semi-axes, and position smoothing."""

    smoothing_radius: float = eqx.field(static=True)
    support_factor: float = eqx.field(static=True)
    position_smoothing_lambda: float = eqx.field(static=True)
    minimum_neighbors: int = eqx.field(static=True)
    k_min: float = eqx.field(static=True)
    k_max: float = eqx.field(static=True)
    maximum_anisotropy: float = eqx.field(static=True)
    anisotropy_scale: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        smoothing_radius: float,
        /,
        *,
        support_factor: float = 2.0,
        position_smoothing_lambda: float = 0.9,
        minimum_neighbors: int = 6,
        k_min: float = 0.25,
        k_max: float = 2.0,
        maximum_anisotropy: float = 4.0,
        anisotropy_scale: float = 1.0,
    ) -> None:
        h = _positive_float(smoothing_radius, "smoothing_radius")
        sf = _positive_float(support_factor, "support_factor")
        lam = float(position_smoothing_lambda)
        if not isfinite(lam) or not (0.0 <= lam <= 1.0):
            raise ValueError("position_smoothing_lambda must lie in [0, 1].")
        n_min = _exact_int(minimum_neighbors, "minimum_neighbors", minimum=1)
        k_lo = _positive_float(k_min, "k_min")
        k_hi = _positive_float(k_max, "k_max")
        if k_lo > k_hi:
            raise ValueError("k_min must not exceed k_max.")
        max_aniso = _positive_float(maximum_anisotropy, "maximum_anisotropy")
        if max_aniso < 1.0:
            raise ValueError("maximum_anisotropy must be >= 1.0.")
        scale = _positive_float(anisotropy_scale, "anisotropy_scale")
        self.smoothing_radius = h
        self.support_factor = sf
        self.position_smoothing_lambda = lam
        self.minimum_neighbors = n_min
        self.k_min = k_lo
        self.k_max = k_hi
        self.maximum_anisotropy = max_aniso
        self.anisotropy_scale = scale
        self.plan_id = canonical_fingerprint(
            {
                "kind": "yu-turk-anisotropy-plan",
                "smoothing_radius": h,
                "support_factor": sf,
                "position_smoothing_lambda": lam,
                "minimum_neighbors": n_min,
                "k_min": k_lo,
                "k_max": k_hi,
                "maximum_anisotropy": max_aniso,
                "anisotropy_scale": scale,
            }
        )

    def _neighborhood_moments_dense(
        self,
        pos: Array,
        active: Array,
        support_radius: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        """Compute weighted mean, covariance, and neighbor count via all-pairs distances."""
        dtype = pos.dtype
        count = pos.shape[0]
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        disp = pos[None, :, :] - pos[:, None, :]  # (N, N, 3): x_j - x_i
        dist = safe_norm(disp, axis=-1)
        ratio = jnp.clip(dist / support_radius, zero, one)
        raw_w = (one - ratio * ratio * ratio) ** 3
        pair_active = active[:, None] & active[None, :] & (dist < support_radius)
        weights = jnp.where(pair_active, raw_w, zero)
        self_mask = jnp.eye(count, dtype=jnp.bool_)
        nbr_count = jnp.sum(pair_active & (~self_mask), axis=1, dtype=jnp.int32)
        weight_sum = jnp.sum(weights, axis=1)
        safe_wsum = jnp.where(weight_sum > zero, weight_sum, one)
        mean_pos = contract("ij,ja->ia", weights, pos) / safe_wsum[:, None]
        mean_pos = jnp.where(
            active[:, None] & (weight_sum[:, None] > zero), mean_pos, pos
        )
        centered = pos[None, :, :] - mean_pos[:, None, :]
        cov = (
            contract("ij,ija,ijb->iab", weights, centered, centered)
            / safe_wsum[:, None, None]
        )
        return mean_pos, cov, nbr_count

    def _neighborhood_moments_pairs(
        self,
        pos: Array,
        active: Array,
        pairs: ParticlePairRelation,
        geometry: ParticlePairGeometry,
        support_radius: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        """Compute weighted mean, covariance, and neighbor count using ``ParticlePairRelation``."""
        if not pairs.same_set:
            raise ValueError("YuTurkAnisotropyPlan requires same_set particle pairs.")
        count = pos.shape[0]
        if pairs.relation.source_size != count:
            raise ValueError(
                "ParticlePairRelation source_size must match positions count."
            )
        if geometry.relation_schema_id != pairs.relation_schema_id:
            raise ValueError("ParticlePairGeometry must match pairs.relation_schema_id.")
        dtype = pos.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        left = pairs.left_indices
        right = pairs.right_indices
        dist = geometry.distance.astype(dtype)
        valid = (
            pairs.valid
            & geometry.valid
            & (left != right)
            & active[left]
            & active[right]
            & (dist < support_radius)
        )
        ratio = jnp.clip(dist / support_radius, zero, one)
        w = jnp.where(valid, (one - ratio * ratio * ratio) ** 3, zero)

        def reduce_pairs(left_val: Array, right_val: Array) -> Array:
            rhs_val = right_val if pairs.unordered else jnp.zeros_like(left_val)
            return scatter_pair_sum(
                pairs,
                left_val,
                rhs_val,
                size=count,
                accumulation="fast",
                valid=valid,
            )

        # Under periodic minimum-image geometry, displacement = min_image(x_left - x_right),
        # so neighbor coordinates in each endpoint's local image are x_left - disp and x_right + disp.
        if geometry.box_id is not None:
            disp = geometry.displacement.astype(dtype)
            right_pos = pos[left] - disp
            left_pos = pos[right] + disp
        else:
            right_pos = pos[right]
            left_pos = pos[left]

        ones_f = jnp.ones_like(dist, dtype=dtype)
        nbr_count = jnp.rint(reduce_pairs(ones_f, ones_f)).astype(jnp.int32)
        w_sum = reduce_pairs(w, w) + jnp.where(active, one, zero)
        # First pass: weighted position sum + self contribution (w_ii = 1)
        pos_sum = reduce_pairs(
            w[:, None] * right_pos,
            w[:, None] * left_pos,
        ) + jnp.where(active[:, None], pos, zero)
        safe_wsum = jnp.where(w_sum > zero, w_sum, one)
        mean_pos = jnp.where(active[:, None], pos_sum / safe_wsum[:, None], pos)
        # Second pass: weighted centered outer product + self contribution
        dr_left = right_pos - mean_pos[left]
        dr_right = left_pos - mean_pos[right]
        outer_left = w[:, None, None] * (dr_left[:, :, None] * dr_left[:, None, :])
        outer_right = w[:, None, None] * (dr_right[:, :, None] * dr_right[:, None, :])
        self_dr = pos - mean_pos
        self_outer = jnp.where(
            active[:, None, None],
            self_dr[:, :, None] * self_dr[:, None, :],
            zero,
        )
        cov_sum = reduce_pairs(outer_left, outer_right) + self_outer
        cov = cov_sum / safe_wsum[:, None, None]
        return mean_pos, cov, nbr_count

    def evaluate(
        self,
        positions: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        pairs: ParticlePairRelation | None = None,
        geometry: ParticlePairGeometry | None = None,
    ) -> YuTurkAnisotropyState:
        """Evaluate Yu-Turk smoothed positions and SPD anisotropy matrices ``G_i``."""
        pos = jnp.asarray(positions)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError("positions must have shape (count, 3).")
        if not jnp.issubdtype(pos.dtype, jnp.inexact):
            pos = pos.astype(jnp.float64)
        dtype = pos.dtype
        count = pos.shape[0]
        active = (
            jnp.ones((count,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != (count,):
            raise ValueError("active_mask must have shape (count,).")
        if (pairs is None) != (geometry is None):
            raise ValueError("pairs and geometry must be supplied together.")

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        h = jnp.asarray(self.smoothing_radius, dtype=dtype)
        support_radius = jnp.asarray(self.support_factor, dtype=dtype) * h
        if pairs is not None and geometry is not None:
            mean_pos, cov, nbr_count = self._neighborhood_moments_pairs(
                pos, active, pairs, geometry, support_radius
            )
        else:
            mean_pos, cov, nbr_count = self._neighborhood_moments_dense(
                pos, active, support_radius
            )

        lam = jnp.asarray(self.position_smoothing_lambda, dtype=dtype)
        has_neighbors = active & (nbr_count > jnp.asarray(0, dtype=jnp.int32))
        smoothed_pos = jnp.where(
            has_neighbors[:, None], (one - lam) * pos + lam * mean_pos, pos
        )

        # Symmetrize & guard non-active/isolated matrices before eigendecomposition
        eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype), (count, 3, 3))
        cov_sym = half * (cov + jnp.swapaxes(cov, -1, -2))
        sufficient = active & (
            nbr_count >= jnp.asarray(self.minimum_neighbors, dtype=jnp.int32)
        )
        safe_cov = jnp.where(sufficient[:, None, None], cov_sym, eye3)
        spectrum = self_adjoint_spectrum(
            Eigenproblem(
                DenseLinearOperator(safe_cov, properties=_SELF_ADJOINT_PROPERTIES)
            )
        )
        eigs = jnp.maximum(spectrum.eigenvalues.astype(dtype), zero)
        vecs = spectrum.eigenvectors.astype(dtype)
        # Positive principal std deviations (sorted ascending by self_adjoint_spectrum)
        std = jnp.sqrt(eigs)
        std_max = std[:, 2]
        eps = jnp.asarray(1.0e-12, dtype=dtype) * h
        valid_aniso = sufficient & spectrum.successful & (std_max > eps)
        safe_max = jnp.where(valid_aniso, std_max, one)
        rel = std / safe_max[:, None]
        min_rel = jnp.asarray(1.0 / self.maximum_anisotropy, dtype=dtype)
        capped_rel = jnp.maximum(rel, min_rel)
        raw_semi = jnp.asarray(self.anisotropy_scale, dtype=dtype) * h * capped_rel
        clamped_semi = jnp.clip(
            raw_semi,
            jnp.asarray(self.k_min, dtype=dtype) * h,
            jnp.asarray(self.k_max, dtype=dtype) * h,
        )

        iso_semi = jnp.broadcast_to(h, (count, 3))
        semi_axes = jnp.where(valid_aniso[:, None], clamped_semi, iso_semi)
        inv_semi = jnp.reciprocal(semi_axes)
        aniso_g = contract("...ik,...k,...jk->...ij", vecs, inv_semi, vecs)
        aniso_g = half * (aniso_g + jnp.swapaxes(aniso_g, -1, -2))
        iso_g = (one / h) * eye3
        anisotropy_matrix = jnp.where(valid_aniso[:, None, None], aniso_g, iso_g)
        principal_axes = jnp.where(valid_aniso[:, None, None], vecs, eye3)
        determinant = jnp.prod(inv_semi, axis=-1)
        isotropic_fallback = active & (~valid_aniso)
        successful = (
            jnp.all(jnp.isfinite(smoothed_pos))
            & jnp.all(jnp.isfinite(anisotropy_matrix))
            & jnp.all(jnp.isfinite(semi_axes))
        )
        return YuTurkAnisotropyState(
            smoothed_positions=smoothed_pos,
            anisotropy_matrix=anisotropy_matrix,
            principal_axes=principal_axes,
            semi_axes=semi_axes,
            determinant=determinant,
            neighbor_count=nbr_count,
            isotropic_fallback=isotropic_fallback,
            successful=successful,
            plan_id=self.plan_id,
        )


# ---------------------------------------------------------------------------
# Sparse SDF Splatting + Composable 3x3x3 Separable Filters
# ---------------------------------------------------------------------------


def _apply_one_sdf_filter(
    state: HaloSparseBlockTopologyState,
    sdf: Array,
    op: SDFFilterOp,
    ambient_value: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> Array:
    """Apply one 3x3x3 separable Gaussian or morphological filter via 1-voxel halo."""
    pad = sync_block_halos(
        state, sdf, ambient_value=ambient_value, boundary_mode=boundary_mode
    )
    w = state.plan.halo_width
    if w > 1:
        trim = w - 1
        pad = pad[:, trim:-trim, trim:-trim, trim:-trim]
    dtype = sdf.dtype
    match op:
        case "gaussian-smooth":
            w_side = jnp.asarray(0.25, dtype=dtype)
            w_mid = jnp.asarray(0.5, dtype=dtype)
            tx = (
                w_side * pad[:, :-2, :, :]
                + w_mid * pad[:, 1:-1, :, :]
                + w_side * pad[:, 2:, :, :]
            )
            ty = (
                w_side * tx[:, :, :-2, :]
                + w_mid * tx[:, :, 1:-1, :]
                + w_side * tx[:, :, 2:, :]
            )
            tz = (
                w_side * ty[:, :, :, :-2]
                + w_mid * ty[:, :, :, 1:-1]
                + w_side * ty[:, :, :, 2:]
            )
        case "morph-grow":
            # 3x3x3 separable minimum grows the negative (phi < 0) interior region.
            tx = jnp.minimum(
                pad[:, :-2, :, :], jnp.minimum(pad[:, 1:-1, :, :], pad[:, 2:, :, :])
            )
            ty = jnp.minimum(
                tx[:, :, :-2, :], jnp.minimum(tx[:, :, 1:-1, :], tx[:, :, 2:, :])
            )
            tz = jnp.minimum(
                ty[:, :, :, :-2], jnp.minimum(ty[:, :, :, 1:-1], ty[:, :, :, 2:])
            )
        case "morph-shrink":
            # 3x3x3 separable maximum erodes the negative (phi < 0) interior region.
            tx = jnp.maximum(
                pad[:, :-2, :, :], jnp.maximum(pad[:, 1:-1, :, :], pad[:, 2:, :, :])
            )
            ty = jnp.maximum(
                tx[:, :, :-2, :], jnp.maximum(tx[:, :, 1:-1, :], tx[:, :, 2:, :])
            )
            tz = jnp.maximum(
                ty[:, :, :, :-2], jnp.maximum(ty[:, :, :, 1:-1], ty[:, :, :, 2:])
            )
        case unreachable:
            assert_never(unreachable)
    active = state.block_active[:, None, None, None]
    return jnp.where(active, tz, ambient_value)


def _splat_particles_to_sparse_sdf(
    state: HaloSparseBlockTopologyState,
    positions: Array,
    active_mask: Array,
    anisotropy_matrix: Array | None,
    semi_axes: Array | None,
    particle_radius: float,
    narrow_band_value: float,
    blend_smoothness: float,
    splat_half_width: int,
    /,
) -> Array:
    """Splat isotropic or Yu-Turk ellipsoidal particles into a narrow-band sparse SDF."""
    dtype = positions.dtype
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    nx, ny, nz = state.plan.logical_shape
    band = jnp.asarray(narrow_band_value, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    spacing = state.plan.voxel_spacing(dtype=dtype)
    lower = state.plan.domain_lower(dtype=dtype)

    offsets_1d = range(-splat_half_width, splat_half_width + 1)
    offsets = jnp.asarray(tuple(product(offsets_1d, repeat=3)), dtype=jnp.int32)  # (S, 3)
    # Center voxel indices for each particle
    v0 = jnp.floor((positions - lower[None, :]) / spacing[None, :]).astype(jnp.int32)
    cand_ijk = v0[:, None, :] + offsets[None, :, :]  # (P, S, 3)
    in_bounds = (
        active_mask[:, None]
        & (cand_ijk[..., 0] >= 0)
        & (cand_ijk[..., 0] < nx)
        & (cand_ijk[..., 1] >= 0)
        & (cand_ijk[..., 1] < ny)
        & (cand_ijk[..., 2] >= 0)
        & (cand_ijk[..., 2] < nz)
    )
    safe_ijk = jnp.where(in_bounds[..., None], cand_ijk, jnp.asarray(0, dtype=jnp.int32))
    voxel_pos = (
        lower[None, None, :]
        + (safe_ijk.astype(dtype) + jnp.asarray(0.5, dtype=dtype))
        * spacing[None, None, :]
    )
    delta = voxel_pos - positions[:, None, :]  # (P, S, 3)

    if anisotropy_matrix is not None and semi_axes is not None:
        # Ellipsoidal signed distance: exact zero set on ||G (x - x_i)|| = 1 with
        # physical gradient-normalized distance phi = d*(d-1) / ||G^2 (x - x_i)||.
        g = anisotropy_matrix.astype(dtype)
        g_delta = contract("pab,psb->psa", g, delta)
        d = safe_norm(g_delta, axis=-1)
        g2_delta = contract("pab,psb->psa", g, g_delta)
        grad_d_norm = safe_norm(g2_delta, axis=-1)
        a_min = jnp.min(semi_axes.astype(dtype), axis=-1)[:, None]
        # Inside center (d near 0) fall back to (d - 1) * a_min cleanly
        nonzero_grad = grad_d_norm > jnp.asarray(1.0e-12, dtype=dtype)
        safe_grad = jnp.where(nonzero_grad, grad_d_norm, one)
        phi_raw = jnp.where(
            nonzero_grad,
            d * (d - one) / safe_grad,
            (d - one) * a_min,
        )
    else:
        r_p = jnp.asarray(particle_radius, dtype=dtype)
        phi_raw = safe_norm(delta, axis=-1) - r_p

    phi_clamped = jnp.minimum(phi_raw, band)
    flat_ids, flat_valid = state.plan.topology_plan.layout.flat_indices(safe_ijk)
    lookup = state.base.lookup(flat_ids, in_bounds & flat_valid)
    valid = lookup.supported & in_bounds & flat_valid
    total_slots = cap * bx * by * bz
    # Extra sink slot at index `total_slots` absorbs invalid entries cleanly without touching slot 0.
    target_slot = jnp.where(
        valid,
        lookup.storage_slots.astype(jnp.int32),
        jnp.asarray(total_slots, dtype=jnp.int32),
    )
    min_buf = jnp.full((total_slots + 1,), band, dtype=dtype)
    min_buf = min_buf.at[target_slot.reshape((-1,))].min(
        jnp.where(valid, phi_clamped, band).reshape((-1,))
    )
    hard_min = min_buf[:total_slots]

    if blend_smoothness <= 0.0:
        sdf_flat = hard_min
    else:
        smooth = jnp.asarray(blend_smoothness, dtype=dtype)
        inv_smooth = one / smooth
        ref_min = min_buf[target_slot]
        in_band = valid & (phi_raw < band)
        # Shift by ref_min so exponent argument is <= 0 (zero overflow/underflow).
        contrib = jnp.where(
            in_band,
            jnp.exp(-inv_smooth * jnp.maximum(phi_clamped - ref_min, zero)),
            zero,
        )
        w_buf = jnp.zeros((total_slots + 1,), dtype=dtype)
        w_buf = w_buf.at[target_slot.reshape((-1,))].add(contrib.reshape((-1,)))
        w_sum = w_buf[:total_slots]
        has_hit = w_sum > zero
        safe_w = jnp.where(has_hit, jnp.maximum(w_sum, one), one)
        sdf_flat = jnp.where(has_hit, hard_min - smooth * jnp.log(safe_w), band)

    sdf = sdf_flat.reshape((cap, bx, by, bz))
    active_blocks = state.block_active[:, None, None, None]
    return jnp.where(active_blocks, sdf, band)


# ---------------------------------------------------------------------------
# Pure-JAX Fixed-Capacity Sparse Marching Cubes & Dual Contouring
# ---------------------------------------------------------------------------


def _topology_boundary_mode(boundary_mode: HaloBoundaryMode, /) -> HaloBoundaryMode:
    """Resolve halo boundary mode for discrete vertex-ID and cell-config topology grids.

    Under ``zero-gradient``, missing neighbor blocks must remain empty (``ambient``)
    rather than duplicating interior vertex IDs or cell configs into ghost halos.
    """
    return "ambient" if boundary_mode == "zero-gradient" else boundary_mode


def _trim_halo_to_one(padded: Array, halo_width: int, /) -> Array:
    if halo_width <= 1:
        return padded
    trim = halo_width - 1
    return padded[:, trim:-trim, trim:-trim, trim:-trim]


def _compute_cube_configs(
    state: HaloSparseBlockTopologyState,
    sdf_pad: Array,
    iso: Array,
    /,
) -> Array:
    """Compute 8-bit inside/outside cube configuration codes for active blocks."""
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    active = state.block_active[:, None, None, None]
    cfg = jnp.zeros((cap, bx, by, bz), dtype=jnp.int32)
    for corner, (dx, dy, dz) in enumerate(_CORNER_OFFSETS):
        c_val = sdf_pad[
            :,
            1 + int(dx) : bx + 1 + int(dx),
            1 + int(dy) : by + 1 + int(dy),
            1 + int(dz) : bz + 1 + int(dz),
        ]
        cfg = cfg | (
            (c_val < iso).astype(jnp.int32) << jnp.asarray(corner, dtype=jnp.int32)
        )
    return jnp.where(active, cfg, jnp.asarray(0, dtype=jnp.int32))


def _mc_extract_edge_vertices(
    state: HaloSparseBlockTopologyState,
    sdf_pad: Array,
    iso: Array,
    vertex_capacity: int,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Phase 1 of Sparse Marching Cubes: pack owned crossing-edge vertices and IDs."""
    dtype = sdf_pad.dtype
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    t_eps = jnp.asarray(1.0e-4, dtype=dtype)

    coords_phys = state.voxel_coordinates(dtype=dtype)
    spacing = state.plan.voxel_spacing(dtype=dtype)
    v000 = sdf_pad[:, 1 : bx + 1, 1 : by + 1, 1 : bz + 1]
    v100 = sdf_pad[:, 2 : bx + 2, 1 : by + 1, 1 : bz + 1]
    v010 = sdf_pad[:, 1 : bx + 1, 2 : by + 2, 1 : bz + 1]
    v001 = sdf_pad[:, 1 : bx + 1, 1 : by + 1, 2 : bz + 2]

    in000 = v000 < iso
    active = state.block_active[:, None, None, None]
    cross_all = jnp.stack(
        (
            active & (in000 != (v100 < iso)),
            active & (in000 != (v010 < iso)),
            active & (in000 != (v001 < iso)),
        ),
        axis=-1,
    )

    def edge_interp(va: Array, vb: Array, axis: int) -> Array:
        denom = vb - va
        safe_d = jnp.where(jnp.abs(denom) > jnp.asarray(1.0e-15, dtype=dtype), denom, one)
        t = jnp.clip((iso - va) / safe_d, t_eps, one - t_eps)
        delta = jnp.zeros((3,), dtype=dtype).at[axis].set(spacing[axis])
        return coords_phys + t[..., None] * delta[None, None, None, None, :]

    edge_pos = jnp.stack(
        (
            edge_interp(v000, v100, 0),
            edge_interp(v000, v010, 1),
            edge_interp(v000, v001, 2),
        ),
        axis=-2,
    )
    flat_cross = cross_all.reshape((-1,))
    required_vertices = jnp.sum(flat_cross, dtype=jnp.int32)
    packed_idx = jnp.nonzero(flat_cross, size=vertex_capacity, fill_value=0)[0]
    v_valid = jnp.arange(vertex_capacity, dtype=jnp.int32) < jnp.minimum(
        required_vertices, jnp.asarray(vertex_capacity, dtype=jnp.int32)
    )
    vertices = jnp.where(v_valid[:, None], edge_pos.reshape((-1, 3))[packed_idx], zero)

    edge_count = flat_cross.shape[0]
    edge_vid_buf = jnp.full((edge_count + 1,), -1, dtype=jnp.int32)
    write_targets = jnp.where(
        v_valid,
        packed_idx.astype(jnp.int32),
        jnp.asarray(edge_count, dtype=jnp.int32),
    )
    edge_vid_buf = edge_vid_buf.at[write_targets].set(
        jnp.arange(vertex_capacity, dtype=jnp.int32)
    )
    edge_vid = edge_vid_buf[:edge_count].reshape((cap, bx, by, bz, 3))
    return vertices, v_valid, required_vertices, edge_vid


def _mc_emit_cell_triangles(
    state: HaloSparseBlockTopologyState,
    sdf_pad: Array,
    iso: Array,
    edge_vid: Array,
    triangle_capacity: int,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[Array, Array, Array]:
    """Phase 2 of Sparse Marching Cubes: halo-sync edge IDs and emit cell triangles."""
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    active = state.block_active[:, None, None, None]
    topo_mode = _topology_boundary_mode(boundary_mode)

    edge_vid_pad = _trim_halo_to_one(
        sync_block_halos(
            state,
            edge_vid,
            ambient_value=jnp.asarray(-1, dtype=jnp.int32),
            boundary_mode=topo_mode,
        ),
        w,
    )
    cfg = _compute_cube_configs(state, sdf_pad, iso)
    if boundary_mode == "zero-gradient":
        # Exclude cells extending into unallocated neighbor blocks so every crossing
        # edge of every emitted cube has an active owner voxel and valid vertex ID.
        active_grid = jnp.broadcast_to(active, (cap, bx, by, bz))
        active_pad = _trim_halo_to_one(
            sync_block_halos(
                state, active_grid, ambient_value=False, boundary_mode="ambient"
            ),
            w,
        )
        cell_supported = active_grid
        for dx, dy, dz in _CORNER_OFFSETS:
            cell_supported = (
                cell_supported
                & active_pad[
                    :,
                    1 + int(dx) : bx + 1 + int(dx),
                    1 + int(dy) : by + 1 + int(dy),
                    1 + int(dz) : bz + 1 + int(dz),
                ]
            )
        cfg = jnp.where(cell_supported, cfg, jnp.asarray(0, dtype=jnp.int32))

    cube_edge_vids = jnp.stack(
        tuple(
            edge_vid_pad[
                :,
                1 + int(_EDGE_LOWER[e, 0]) : bx + 1 + int(_EDGE_LOWER[e, 0]),
                1 + int(_EDGE_LOWER[e, 1]) : by + 1 + int(_EDGE_LOWER[e, 1]),
                1 + int(_EDGE_LOWER[e, 2]) : bz + 1 + int(_EDGE_LOWER[e, 2]),
                int(_EDGE_AXIS[e]),
            ]
            for e in range(12)
        ),
        axis=-1,
    )
    tri_table = jnp.asarray(_MC_TRI_TABLE, dtype=jnp.int32)
    tri_counts = jnp.asarray(_MC_TRI_COUNT, dtype=jnp.int32)
    cell_tri_edges = tri_table[cfg]
    cell_tri_valid_slot = (
        jnp.arange(5, dtype=jnp.int32)[None, None, None, None, :]
        < tri_counts[cfg][..., None]
    )
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    safe_edges = jnp.maximum(cell_tri_edges, zero_i)
    tri_vids = jnp.take_along_axis(
        cube_edge_vids[..., None, :].repeat(5, axis=-2),
        safe_edges,
        axis=-1,
    )
    tri_present = active[..., None] & cell_tri_valid_slot
    required_triangles = jnp.sum(tri_present, dtype=jnp.int32)
    tri_valid_all = (
        tri_present
        & (tri_vids[..., 0] >= zero_i)
        & (tri_vids[..., 1] >= zero_i)
        & (tri_vids[..., 2] >= zero_i)
        & (tri_vids[..., 0] != tri_vids[..., 1])
        & (tri_vids[..., 1] != tri_vids[..., 2])
        & (tri_vids[..., 2] != tri_vids[..., 0])
    )
    flat_tri_valid = tri_valid_all.reshape((-1,))
    emitted_triangles = jnp.sum(flat_tri_valid, dtype=jnp.int32)
    packed_tri_idx = jnp.nonzero(flat_tri_valid, size=triangle_capacity, fill_value=0)[0]
    t_valid = jnp.arange(triangle_capacity, dtype=jnp.int32) < jnp.minimum(
        emitted_triangles, jnp.asarray(triangle_capacity, dtype=jnp.int32)
    )
    triangles = jnp.where(
        t_valid[:, None], tri_vids.reshape((-1, 3))[packed_tri_idx], zero_i
    )
    return triangles, t_valid, required_triangles


def _extract_sparse_marching_cubes(
    state: HaloSparseBlockTopologyState,
    sdf: Array,
    iso_value: float,
    vertex_capacity: int,
    triangle_capacity: int,
    ambient_value: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fixed-capacity shared-vertex Sparse Marching Cubes via halo-synced edge IDs."""
    iso = jnp.asarray(iso_value, dtype=sdf.dtype)
    sdf_pad = _trim_halo_to_one(
        sync_block_halos(
            state, sdf, ambient_value=ambient_value, boundary_mode=boundary_mode
        ),
        state.plan.halo_width,
    )
    vertices, v_valid, required_vertices, edge_vid = _mc_extract_edge_vertices(
        state, sdf_pad, iso, vertex_capacity
    )
    triangles, t_valid, required_triangles = _mc_emit_cell_triangles(
        state, sdf_pad, iso, edge_vid, triangle_capacity, boundary_mode
    )
    return vertices, v_valid, required_vertices, triangles, t_valid, required_triangles


def _solve_batched_qef(
    anchors: Array,
    normals: Array,
    anchor_mask: Array,
    cell_lower: Array,
    cell_upper: Array,
    regularization: float,
    /,
) -> Array:
    """Pure-JAX batched regularized 3x3 QEF solve via ``SmallLinearSolvePlan(3)``."""
    dtype = anchors.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    mask_f = anchor_mask.astype(dtype)
    count = jnp.maximum(jnp.sum(mask_f, axis=-1), one)
    mass = jnp.sum(anchors * mask_f[..., None], axis=-2) / count[:, None]
    rel = anchors - mass[:, None, :]
    normal_matrix = contract("vki,vkj,vk->vij", normals, normals, mask_f)
    rhs = contract(
        "vki,vk,vk->vi",
        normals,
        contract("vki,vki->vk", normals, rel),
        mask_f,
    )
    eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
    cell_center = jnp.asarray(0.5, dtype=dtype) * (cell_lower + cell_upper)
    vertex = jnp.clip(mass, cell_lower, cell_upper)
    accepted = jnp.zeros((anchors.shape[0],), dtype=jnp.bool_)
    tol = jnp.asarray(1.0e-6, dtype=dtype) * jnp.maximum(
        safe_norm(cell_upper - cell_lower, axis=-1), one
    )

    for scale in _QEF_REG_SCALES:
        weight = jnp.asarray(regularization * scale, dtype=dtype)
        mat = normal_matrix + (weight * count)[:, None, None] * eye3
        solved = solve_small_linear(_QEF_SOLVE_PLAN, mat, rhs)
        candidate = mass + solved.value
        in_cell = (
            solved.successful
            & jnp.all(jnp.isfinite(candidate), axis=-1)
            & jnp.all(candidate >= cell_lower - tol[:, None], axis=-1)
            & jnp.all(candidate <= cell_upper + tol[:, None], axis=-1)
        )
        take = (~accepted) & in_cell
        vertex = jnp.where(
            take[:, None], jnp.clip(candidate, cell_lower, cell_upper), vertex
        )
        accepted = accepted | in_cell

    valid_any = jnp.sum(mask_f, axis=-1) > zero
    return jnp.where(valid_any[:, None], vertex, cell_center)


def _dc_compute_edge_anchors(
    sdf_pad: Array,
    grad_pad: Array,
    cell_lower: Array,
    spacing: Array,
    b_v: Array,
    ix_v: Array,
    iy_v: Array,
    iz_v: Array,
    iso: Array,
    /,
) -> tuple[Array, Array]:
    """Interpolate crossing positions and unit normals on all 12 cube edges."""
    dtype = sdf_pad.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    t_eps = jnp.asarray(1.0e-4, dtype=dtype)
    corner_offsets_i = jnp.asarray(_CORNER_OFFSETS, dtype=jnp.int32)
    corner_offsets_f = corner_offsets_i.astype(dtype)
    cube_edges_i = jnp.asarray(_CUBE_EDGES, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    px_c = ix_v[:, None] + one_i + corner_offsets_i[None, :, 0]
    py_c = iy_v[:, None] + one_i + corner_offsets_i[None, :, 1]
    pz_c = iz_v[:, None] + one_i + corner_offsets_i[None, :, 2]
    corner_sdf = sdf_pad[b_v[:, None], px_c, py_c, pz_c]
    corner_grad = grad_pad[b_v[:, None], px_c, py_c, pz_c]
    corner_pos = (
        cell_lower[:, None, :] + corner_offsets_f[None, :, :] * spacing[None, None, :]
    )
    e0, e1 = cube_edges_i[:, 0], cube_edges_i[:, 1]
    va, vb = corner_sdf[:, e0], corner_sdf[:, e1]
    denom = vb - va
    safe_d = jnp.where(jnp.abs(denom) > jnp.asarray(1.0e-15, dtype=dtype), denom, one)
    t_edge = jnp.clip((iso - va) / safe_d, t_eps, one - t_eps)
    anchors = corner_pos[:, e0, :] + t_edge[..., None] * (
        corner_pos[:, e1, :] - corner_pos[:, e0, :]
    )
    raw_normals = (one - t_edge[..., None]) * corner_grad[:, e0, :] + t_edge[
        ..., None
    ] * corner_grad[:, e1, :]
    n_norm = safe_norm(raw_normals, axis=-1)
    good_n = n_norm > jnp.asarray(1.0e-12, dtype=dtype)
    safe_nn = jnp.where(good_n, n_norm, one)
    fallback_n = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, 1.0), dtype=dtype), raw_normals.shape
    )
    unit_normals = jnp.where(
        good_n[..., None], raw_normals / safe_nn[..., None], fallback_n
    )
    return anchors, unit_normals


def _dc_solve_dual_vertices(
    state: HaloSparseBlockTopologyState,
    sdf_pad: Array,
    iso: Array,
    vertex_capacity: int,
    qef_regularization: float,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Phase 1 of Sparse Dual Contouring: solve batched 3x3 QEF vertices per active component."""
    dtype = sdf_pad.dtype
    cap = state.plan.block_capacity
    bx, by, bz = state.plan.block_shape
    zero = jnp.asarray(0.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    spacing = state.plan.voxel_spacing(dtype=dtype)

    gx = (
        sdf_pad[:, 2 : bx + 2, 1 : by + 1, 1 : bz + 1]
        - sdf_pad[:, 0:bx, 1 : by + 1, 1 : bz + 1]
    ) / (two * spacing[0])
    gy = (
        sdf_pad[:, 1 : bx + 1, 2 : by + 2, 1 : bz + 1]
        - sdf_pad[:, 1 : bx + 1, 0:by, 1 : bz + 1]
    ) / (two * spacing[1])
    gz = (
        sdf_pad[:, 1 : bx + 1, 1 : by + 1, 2 : bz + 2]
        - sdf_pad[:, 1 : bx + 1, 1 : by + 1, 0:bz]
    ) / (two * spacing[2])
    grad_pad = _trim_halo_to_one(
        sync_block_halos(
            state,
            jnp.stack((gx, gy, gz), axis=-1),
            ambient_value=0.0,
            boundary_mode="zero-gradient",
        ),
        state.plan.halo_width,
    )

    active = state.block_active[:, None, None, None]
    cfg = _compute_cube_configs(state, sdf_pad, iso)
    comp_count_lut = jnp.asarray(_COMPONENT_COUNT, dtype=jnp.int32)
    edge_comp_lut = jnp.asarray(_EDGE_COMPONENT, dtype=jnp.int32)
    is_sign_change = (cfg != jnp.asarray(0, dtype=jnp.int32)) & (
        cfg != jnp.asarray(255, dtype=jnp.int32)
    )
    cell_comp_counts = jnp.where(
        is_sign_change, comp_count_lut[cfg], jnp.asarray(0, dtype=jnp.int32)
    )
    comp_slot_mask = active[..., None] & (
        jnp.arange(4, dtype=jnp.int32)[None, None, None, None, :]
        < cell_comp_counts[..., None]
    )
    flat_comp_mask = comp_slot_mask.reshape((-1,))
    required_vertices = jnp.sum(flat_comp_mask, dtype=jnp.int32)
    packed_comp_idx = jnp.nonzero(flat_comp_mask, size=vertex_capacity, fill_value=0)[0]
    v_valid = jnp.arange(vertex_capacity, dtype=jnp.int32) < jnp.minimum(
        required_vertices, jnp.asarray(vertex_capacity, dtype=jnp.int32)
    )

    total_comp_slots = flat_comp_mask.shape[0]
    vid_buf = jnp.full((total_comp_slots + 1,), -1, dtype=jnp.int32)
    write_targets = jnp.where(
        v_valid,
        packed_comp_idx.astype(jnp.int32),
        jnp.asarray(total_comp_slots, dtype=jnp.int32),
    )
    vid_buf = vid_buf.at[write_targets].set(jnp.arange(vertex_capacity, dtype=jnp.int32))
    cell_comp_vid = vid_buf[:total_comp_slots].reshape((cap, bx, by, bz, 4))

    comp_id = (packed_comp_idx % 4).astype(jnp.int32)
    cell_flat = (packed_comp_idx // 4).astype(jnp.int32)
    iz_v = (cell_flat % bz).astype(jnp.int32)
    iy_v = ((cell_flat // bz) % by).astype(jnp.int32)
    ix_v = ((cell_flat // (bz * by)) % bx).astype(jnp.int32)
    b_v = (cell_flat // (bz * by * bx)).astype(jnp.int32)
    cfg_v = cfg[b_v, ix_v, iy_v, iz_v]

    coords_phys = state.voxel_coordinates(dtype=dtype)
    cell_lower = coords_phys[b_v, ix_v, iy_v, iz_v]
    cell_upper = cell_lower + spacing[None, :]
    anchors, unit_normals = _dc_compute_edge_anchors(
        sdf_pad, grad_pad, cell_lower, spacing, b_v, ix_v, iy_v, iz_v, iso
    )
    anchor_mask = (edge_comp_lut[cfg_v] == comp_id[:, None]) & v_valid[:, None]
    solved_verts = _solve_batched_qef(
        anchors, unit_normals, anchor_mask, cell_lower, cell_upper, qef_regularization
    )
    vertices = jnp.where(v_valid[:, None], solved_verts, zero)
    return vertices, v_valid, required_vertices, cell_comp_vid, cfg


def _dc_axis_quad_triangles(
    axis: int,
    in0: Array,
    in1: Array,
    active: Array,
    cfg_pad: Array,
    vid_pad: Array,
    vertices: Array,
    block_shape: tuple[int, int, int],
    comp_of_lut: Array,
    corner_lookup_arr: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Emit oriented dual quad triangles for crossing edges along one Cartesian axis."""
    bx, by, bz = block_shape
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    neg_one = jnp.asarray(-1, dtype=jnp.int32)
    full_cfg = jnp.asarray(255, dtype=jnp.int32)
    crossing = active & (in0 != in1)
    inc_offsets = _INCIDENT_CELL_OFFSETS[axis]
    axis_unit = np.eye(3, dtype=np.int64)[axis]

    quad_vids_list: list[Array] = []
    quad_comp_ok = crossing
    for q_idx in range(4):
        dx = int(inc_offsets[q_idx, 0])
        dy = int(inc_offsets[q_idx, 1])
        dz = int(inc_offsets[q_idx, 2])
        c_cfg = cfg_pad[
            :,
            1 + dx : bx + 1 + dx,
            1 + dy : by + 1 + dy,
            1 + dz : bz + 1 + dz,
        ]
        c_vids = vid_pad[
            :,
            1 + dx : bx + 1 + dx,
            1 + dy : by + 1 + dy,
            1 + dz : bz + 1 + dz,
            :,
        ]
        corner_lo = corner_lookup_arr[-dx, -dy, -dz]
        corner_hi = corner_lookup_arr[
            int(axis_unit[0]) - dx,
            int(axis_unit[1]) - dy,
            int(axis_unit[2]) - dz,
        ]
        corner_idx = jnp.where(in0, corner_lo, corner_hi)
        comp_idx = comp_of_lut[c_cfg, corner_idx]
        cell_ok = (c_cfg != zero_i) & (c_cfg != full_cfg) & (comp_idx >= zero_i)
        quad_comp_ok = quad_comp_ok & cell_ok
        safe_comp = jnp.maximum(comp_idx, zero_i)
        picked = jnp.take_along_axis(c_vids, safe_comp[..., None], axis=-1)[..., 0]
        quad_vids_list.append(jnp.where(cell_ok, picked, neg_one))

    q0, q1, q2, q3 = quad_vids_list
    quad_ok = (
        quad_comp_ok
        & (q0 >= zero_i)
        & (q1 >= zero_i)
        & (q2 >= zero_i)
        & (q3 >= zero_i)
        & (q0 != q1)
        & (q1 != q2)
        & (q2 != q3)
        & (q3 != q0)
        & (q0 != q2)
        & (q1 != q3)
    )
    sq0, sq1 = jnp.maximum(q0, zero_i), jnp.maximum(q1, zero_i)
    sq2, sq3 = jnp.maximum(q2, zero_i), jnp.maximum(q3, zero_i)
    short_02 = safe_norm(vertices[sq0] - vertices[sq2], axis=-1) <= safe_norm(
        vertices[sq1] - vertices[sq3], axis=-1
    )
    t0_raw = jnp.where(
        short_02[..., None],
        jnp.stack((sq0, sq1, sq2), axis=-1),
        jnp.stack((sq0, sq1, sq3), axis=-1),
    )
    t1_raw = jnp.where(
        short_02[..., None],
        jnp.stack((sq0, sq2, sq3), axis=-1),
        jnp.stack((sq1, sq2, sq3), axis=-1),
    )
    flip = (~in0)[..., None]
    t0 = jnp.where(flip, t0_raw[..., (0, 2, 1)], t0_raw)
    t1 = jnp.where(flip, t1_raw[..., (0, 2, 1)], t1_raw)
    return (
        jnp.stack((t0, t1), axis=-2).reshape((-1, 3)),
        jnp.stack((quad_ok, quad_ok), axis=-1).reshape((-1,)),
        jnp.stack((quad_comp_ok, quad_comp_ok), axis=-1).reshape((-1,)),
    )


def _dc_emit_dual_triangles(
    state: HaloSparseBlockTopologyState,
    sdf_pad: Array,
    iso: Array,
    vertices: Array,
    cell_comp_vid: Array,
    cfg: Array,
    triangle_capacity: int,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[Array, Array, Array]:
    """Phase 2 of Sparse Dual Contouring: emit oriented dual quads along crossing edges."""
    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    active = state.block_active[:, None, None, None]
    comp_of_lut = jnp.asarray(_COMPONENT_OF, dtype=jnp.int32)
    corner_lookup_arr = jnp.asarray(_CORNER_LOOKUP, dtype=jnp.int32)
    topo_mode = _topology_boundary_mode(boundary_mode)

    vid_pad = _trim_halo_to_one(
        sync_block_halos(
            state,
            cell_comp_vid,
            ambient_value=jnp.asarray(-1, dtype=jnp.int32),
            boundary_mode=topo_mode,
        ),
        w,
    )
    cfg_pad = _trim_halo_to_one(
        sync_block_halos(
            state,
            cfg,
            ambient_value=jnp.asarray(0, dtype=jnp.int32),
            boundary_mode=topo_mode,
        ),
        w,
    )
    in0 = sdf_pad[:, 1 : bx + 1, 1 : by + 1, 1 : bz + 1] < iso
    upper_in_axes = (
        sdf_pad[:, 2 : bx + 2, 1 : by + 1, 1 : bz + 1] < iso,
        sdf_pad[:, 1 : bx + 1, 2 : by + 2, 1 : bz + 1] < iso,
        sdf_pad[:, 1 : bx + 1, 1 : by + 1, 2 : bz + 2] < iso,
    )
    axis_results = tuple(
        _dc_axis_quad_triangles(
            axis,
            in0,
            upper_in_axes[axis],
            active,
            cfg_pad,
            vid_pad,
            vertices,
            (bx, by, bz),
            comp_of_lut,
            corner_lookup_arr,
        )
        for axis in range(3)
    )
    flat_tris = jnp.concatenate(tuple(r[0] for r in axis_results), axis=0)
    flat_tri_valid = jnp.concatenate(tuple(r[1] for r in axis_results), axis=0)
    flat_tri_req = jnp.concatenate(tuple(r[2] for r in axis_results), axis=0)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    required_triangles = jnp.sum(flat_tri_req, dtype=jnp.int32)
    emitted_triangles = jnp.sum(flat_tri_valid, dtype=jnp.int32)
    packed_tri_idx = jnp.nonzero(flat_tri_valid, size=triangle_capacity, fill_value=0)[0]
    t_valid = jnp.arange(triangle_capacity, dtype=jnp.int32) < jnp.minimum(
        emitted_triangles, jnp.asarray(triangle_capacity, dtype=jnp.int32)
    )
    triangles = jnp.where(t_valid[:, None], flat_tris[packed_tri_idx], zero_i)
    return triangles, t_valid, required_triangles


def _extract_sparse_dual_contouring(
    state: HaloSparseBlockTopologyState,
    sdf: Array,
    iso_value: float,
    vertex_capacity: int,
    triangle_capacity: int,
    qef_regularization: float,
    ambient_value: Array,
    boundary_mode: HaloBoundaryMode,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fixed-capacity Sparse Dual Contouring reusing ``_discovery.py`` tables + QEF."""
    iso = jnp.asarray(iso_value, dtype=sdf.dtype)
    sdf_pad = _trim_halo_to_one(
        sync_block_halos(
            state, sdf, ambient_value=ambient_value, boundary_mode=boundary_mode
        ),
        state.plan.halo_width,
    )
    vertices, v_valid, required_vertices, cell_comp_vid, cfg = _dc_solve_dual_vertices(
        state, sdf_pad, iso, vertex_capacity, qef_regularization
    )
    triangles, t_valid, required_triangles = _dc_emit_dual_triangles(
        state,
        sdf_pad,
        iso,
        vertices,
        cell_comp_vid,
        cfg,
        triangle_capacity,
        boundary_mode,
    )
    return vertices, v_valid, required_vertices, triangles, t_valid, required_triangles


# ---------------------------------------------------------------------------
# Angle-Weighted Non-Shrinking Taubin Smoothing & Area-Weighted Vertex Normals
# ---------------------------------------------------------------------------


def _angle_weighted_laplacian(
    vertices: Array,
    triangles: Array,
    triangle_valid: Array,
    vertex_valid: Array,
    /,
) -> Array:
    """Compute positive interior-angle-weighted umbrella Laplacian per vertex."""
    dtype = vertices.dtype
    v_cap = vertices.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    i0 = triangles[:, 0]
    i1 = triangles[:, 1]
    i2 = triangles[:, 2]
    p0 = vertices[i0]
    p1 = vertices[i1]
    p2 = vertices[i2]

    def corner_angle(u: Array, v: Array) -> Array:
        cross_n = safe_norm(jnp.cross(u, v, axis=-1), axis=-1)
        dot_uv = jnp.sum(u * v, axis=-1)
        return jnp.arctan2(cross_n, dot_uv)

    a0 = corner_angle(p1 - p0, p2 - p0)  # opposite edge (1, 2)
    a1 = corner_angle(p2 - p1, p0 - p1)  # opposite edge (2, 0)
    a2 = corner_angle(p0 - p2, p1 - p2)  # opposite edge (0, 1)
    mask_f = triangle_valid.astype(dtype)
    w01 = mask_f * a2
    w12 = mask_f * a0
    w20 = mask_f * a1

    sink = jnp.asarray(v_cap, dtype=jnp.int32)
    s0 = jnp.where(triangle_valid, i0, sink)
    s1 = jnp.where(triangle_valid, i1, sink)
    s2 = jnp.where(triangle_valid, i2, sink)

    disp = jnp.zeros((v_cap + 1, 3), dtype=dtype)
    wsum = jnp.zeros((v_cap + 1,), dtype=dtype)
    # Edge (0, 1)
    d01 = w01[:, None] * (p1 - p0)
    disp = disp.at[s0].add(d01).at[s1].add(-d01)
    wsum = wsum.at[s0].add(w01).at[s1].add(w01)
    # Edge (1, 2)
    d12 = w12[:, None] * (p2 - p1)
    disp = disp.at[s1].add(d12).at[s2].add(-d12)
    wsum = wsum.at[s1].add(w12).at[s2].add(w12)
    # Edge (2, 0)
    d20 = w20[:, None] * (p0 - p2)
    disp = disp.at[s2].add(d20).at[s0].add(-d20)
    wsum = wsum.at[s2].add(w20).at[s0].add(w20)

    w_v = wsum[:v_cap]
    has_w = vertex_valid & (w_v > zero)
    safe_w = jnp.where(has_w, w_v, one)
    return jnp.where(has_w[:, None], disp[:v_cap] / safe_w[:, None], zero)


def _taubin_smooth(
    vertices: Array,
    triangles: Array,
    triangle_valid: Array,
    vertex_valid: Array,
    *,
    iterations: int,
    taubin_lambda: float,
    taubin_mu: float,
) -> Array:
    """Non-shrinking angle-weighted Taubin (lambda, mu) surface smoothing."""
    if iterations <= 0:
        return vertices
    dtype = vertices.dtype
    lam = jnp.asarray(taubin_lambda, dtype=dtype)
    mu = jnp.asarray(taubin_mu, dtype=dtype)

    def body(_: Array, current: Array) -> Array:
        lap1 = _angle_weighted_laplacian(current, triangles, triangle_valid, vertex_valid)
        mid = jnp.where(vertex_valid[:, None], current + lam * lap1, current)
        lap2 = _angle_weighted_laplacian(mid, triangles, triangle_valid, vertex_valid)
        return jnp.where(vertex_valid[:, None], mid + mu * lap2, mid)

    return jax.lax.fori_loop(0, iterations, body, vertices)


def _area_weighted_vertex_normals(
    vertices: Array,
    triangles: Array,
    triangle_valid: Array,
    vertex_valid: Array,
    /,
) -> Array:
    """Compute area-weighted unit vertex normals via cross-product scatter."""
    dtype = vertices.dtype
    v_cap = vertices.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    i0, i1, i2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
    face_cross = jnp.where(
        triangle_valid[:, None], jnp.cross(p1 - p0, p2 - p0, axis=-1), zero
    )
    sink = jnp.asarray(v_cap, dtype=jnp.int32)
    s0 = jnp.where(triangle_valid, i0, sink)
    s1 = jnp.where(triangle_valid, i1, sink)
    s2 = jnp.where(triangle_valid, i2, sink)
    accum = jnp.zeros((v_cap + 1, 3), dtype=dtype)
    accum = accum.at[s0].add(face_cross).at[s1].add(face_cross).at[s2].add(face_cross)
    raw = accum[:v_cap]
    norm = safe_norm(raw, axis=-1)
    good = vertex_valid & (norm > jnp.asarray(1.0e-15, dtype=dtype))
    safe_n = jnp.where(good, norm, one)
    return jnp.where(good[:, None], raw / safe_n[:, None], zero)


@final
class ExtractedSurfaceMesh(StrictModule):
    """Fixed-capacity extracted isosurface with normals and fail-closed watermarks."""

    vertices: Array
    vertex_normals: Array
    vertex_valid: Array
    triangles: Array
    triangle_valid: Array
    vertex_count: Array
    required_vertices: Array
    triangle_count: Array
    required_triangles: Array
    vertex_overflow: Array
    triangle_overflow: Array
    capacity_sufficient: Array
    finite: Array
    successful: Array
    algorithm: IsosurfaceAlgorithm = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def to_triangle_mesh(self, /, *, source_id: str | None = None) -> TriangleMesh:
        """Convert validated active surface triangles into ``TriangleMesh`` for rendering."""
        if not bool(np.asarray(self.capacity_sufficient)):
            raise ValueError(
                "ExtractedSurfaceMesh overflowed its fixed vertex or triangle capacity "
                f"(vertices {int(np.asarray(self.required_vertices))}/{self.vertices.shape[0]}, "
                f"triangles {int(np.asarray(self.required_triangles))}/{self.triangles.shape[0]})."
            )
        if not bool(np.asarray(self.successful)):
            raise ValueError("ExtractedSurfaceMesh is invalid or non-finite.")
        verts_host = np.asarray(self.vertices, dtype=np.float64)
        tris_host = np.asarray(self.triangles, dtype=np.int32)
        t_valid = np.asarray(self.triangle_valid, dtype=np.bool_)
        active_tris = tris_host[t_valid]
        if active_tris.shape[0] == 0:
            raise ValueError("ExtractedSurfaceMesh contains no active triangles.")
        # Compact only referenced vertices so TriangleMesh has zero orphan slots.
        used_vertices, inverse = np.unique(
            active_tris.reshape((-1,)), return_inverse=True
        )
        compact_vertices = verts_host[used_vertices]
        compact_faces = inverse.reshape((-1, 3)).astype(np.int32)
        sid = (
            source_id
            if source_id is not None
            else f"extracted-surface-{self.plan_id[:12]}"
        )
        return TriangleMesh(compact_vertices, compact_faces, source_id=sid)


@final
class SparseIsosurfaceExtractionPlan(StrictModule, NonTrainableState):
    """Sparse block particle SDF splatting, filtering, MC/DC extraction, and Taubin smoothing."""

    halo_plan: HaloSparseBlockTopologyPlan
    algorithm: IsosurfaceAlgorithm = eqx.field(static=True)
    filter_ops: tuple[SDFFilterOp, ...] = eqx.field(static=True)
    vertex_capacity: int = eqx.field(static=True)
    triangle_capacity: int = eqx.field(static=True)
    iso_value: float = eqx.field(static=True)
    particle_radius: float = eqx.field(static=True)
    narrow_band_value: float = eqx.field(static=True)
    blend_smoothness: float = eqx.field(static=True)
    splat_half_width: int = eqx.field(static=True)
    qef_regularization: float = eqx.field(static=True)
    smoothing_iterations: int = eqx.field(static=True)
    taubin_lambda: float = eqx.field(static=True)
    taubin_mu: float = eqx.field(static=True)
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        halo_plan: HaloSparseBlockTopologyPlan,
        /,
        *,
        algorithm: IsosurfaceAlgorithm = "marching-cubes",
        filter_ops: tuple[SDFFilterOp, ...] = (),
        vertex_capacity: int = 8192,
        triangle_capacity: int = 16384,
        iso_value: float = 0.0,
        particle_radius: float = 0.08,
        narrow_band_value: float | None = None,
        blend_smoothness: float = 0.02,
        splat_half_width: int | None = None,
        qef_regularization: float = 1.0e-3,
        smoothing_iterations: int = 0,
        taubin_lambda: float = 0.5,
        taubin_mu: float = -0.53,
        boundary_mode: HaloBoundaryMode = "ambient",
    ) -> None:
        algo = parse(algorithm, IsosurfaceAlgorithm, "algorithm")
        ops = tuple(parse(op, SDFFilterOp, "filter_ops") for op in filter_ops)
        v_cap = _exact_int(vertex_capacity, "vertex_capacity", minimum=1)
        t_cap = _exact_int(triangle_capacity, "triangle_capacity", minimum=1)
        iso = float(iso_value)
        if not isfinite(iso):
            raise ValueError("iso_value must be finite.")
        radius = _positive_float(particle_radius, "particle_radius")
        band = (
            3.0 * radius
            if narrow_band_value is None
            else _positive_float(narrow_band_value, "narrow_band_value")
        )
        blend = _nonnegative_float(blend_smoothness, "blend_smoothness")
        if splat_half_width is None:
            min_h = float(np.min(np.asarray(halo_plan.voxel_spacing(dtype=jnp.float64))))
            half_w = max(2, int(ceil((radius + band) / max(min_h, 1.0e-12))))
        else:
            half_w = _exact_int(splat_half_width, "splat_half_width", minimum=1)
        qef_reg = _positive_float(qef_regularization, "qef_regularization")
        smooth_iters = _exact_int(smoothing_iterations, "smoothing_iterations", minimum=0)
        t_lam = float(taubin_lambda)
        t_mu = float(taubin_mu)
        if not isfinite(t_lam) or not (0.0 < t_lam < 1.0):
            raise ValueError("taubin_lambda must lie strictly in (0, 1).")
        if not isfinite(t_mu) or not (-1.0 < t_mu < 0.0):
            raise ValueError("taubin_mu must lie strictly in (-1, 0).")
        if smooth_iters > 0 and t_mu >= -t_lam:
            raise ValueError(
                "taubin_mu must satisfy taubin_mu < -taubin_lambda when smoothing_iterations > 0."
            )
        mode = parse(boundary_mode, HaloBoundaryMode, "boundary_mode")

        self.halo_plan = halo_plan
        self.algorithm = algo
        self.filter_ops = ops
        self.vertex_capacity = v_cap
        self.triangle_capacity = t_cap
        self.iso_value = iso
        self.particle_radius = radius
        self.narrow_band_value = band
        self.blend_smoothness = blend
        self.splat_half_width = half_w
        self.qef_regularization = qef_reg
        self.smoothing_iterations = smooth_iters
        self.taubin_lambda = t_lam
        self.taubin_mu = t_mu
        self.boundary_mode = mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sparse-isosurface-extraction-plan",
                "halo_plan": halo_plan.plan_id,
                "algorithm": algo,
                "filter_ops": list(ops),
                "vertex_capacity": v_cap,
                "triangle_capacity": t_cap,
                "iso_value": iso,
                "particle_radius": radius,
                "narrow_band_value": band,
                "blend_smoothness": blend,
                "splat_half_width": half_w,
                "qef_regularization": qef_reg,
                "smoothing_iterations": smooth_iters,
                "taubin_lambda": t_lam,
                "taubin_mu": t_mu,
                "boundary_mode": mode,
            }
        )

    def prepare(self, /) -> PreparedSparseIsosurfaceExtraction:
        """Prepare immutable sparse isosurface extraction owner."""
        return PreparedSparseIsosurfaceExtraction(self)


@final
class PreparedSparseIsosurfaceExtraction(StrictModule, NonTrainableState):
    """Prepared pure-JAX sparse particle-to-SDF & MC/DC isosurface extractor."""

    plan: SparseIsosurfaceExtractionPlan
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: SparseIsosurfaceExtractionPlan, /) -> None:
        self.plan = plan
        self.prepared_id = canonical_fingerprint(
            {"kind": "prepared-sparse-isosurface-extraction", "plan": plan.plan_id}
        )

    @checked
    def splat_particles(
        self,
        state: HaloSparseBlockTopologyState,
        positions: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        anisotropy: YuTurkAnisotropyState | None = None,
    ) -> Array:
        """Splat isotropic or Yu-Turk ellipsoidal particles into a sparse block SDF."""
        if state.plan.plan_id != self.plan.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        pos = jnp.asarray(
            anisotropy.smoothed_positions if anisotropy is not None else positions
        )
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError("positions must have shape (count, 3).")
        if not jnp.issubdtype(pos.dtype, jnp.inexact):
            pos = pos.astype(jnp.float64)
        mask = (
            jnp.ones((pos.shape[0],), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if mask.shape != (pos.shape[0],):
            raise ValueError("active_mask must have shape (count,).")
        aniso_mat = None if anisotropy is None else anisotropy.anisotropy_matrix
        semi_axes = None if anisotropy is None else anisotropy.semi_axes
        return _splat_particles_to_sparse_sdf(
            state,
            pos,
            mask,
            aniso_mat,
            semi_axes,
            self.plan.particle_radius,
            self.plan.narrow_band_value,
            self.plan.blend_smoothness,
            self.plan.splat_half_width,
        )

    @checked
    def filter_sdf(
        self,
        state: HaloSparseBlockTopologyState,
        sdf: ArrayLike,
        /,
        *,
        filter_ops: tuple[SDFFilterOp, ...] | None = None,
    ) -> Array:
        """Apply composable 3x3x3 separable Gaussian and morphological SDF filters."""
        if state.plan.plan_id != self.plan.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        field = jnp.asarray(sdf)
        expected = (state.plan.block_capacity,) + state.plan.block_shape
        if field.shape != expected:
            raise ValueError(f"sdf must have shape {expected}; got {field.shape}.")
        if not jnp.issubdtype(field.dtype, jnp.inexact):
            field = field.astype(jnp.float64)
        ops = (
            self.plan.filter_ops
            if filter_ops is None
            else tuple(parse(op, SDFFilterOp, "filter_ops") for op in filter_ops)
        )
        ambient = jnp.asarray(self.plan.narrow_band_value, dtype=field.dtype)
        current = field
        for op in ops:
            current = _apply_one_sdf_filter(
                state, current, op, ambient, self.plan.boundary_mode
            )
        return current

    @checked
    def extract_from_sdf(
        self,
        state: HaloSparseBlockTopologyState,
        sdf: ArrayLike,
        /,
        *,
        apply_filters: bool = True,
    ) -> ExtractedSurfaceMesh:
        """Extract a fixed-capacity surface mesh from a sparse block SDF."""
        if state.plan.plan_id != self.plan.halo_plan.plan_id:
            raise ValueError("state belongs to another HaloSparseBlockTopologyPlan.")
        field = jnp.asarray(sdf)
        expected = (state.plan.block_capacity,) + state.plan.block_shape
        if field.shape != expected:
            raise ValueError(f"sdf must have shape {expected}; got {field.shape}.")
        if not jnp.issubdtype(field.dtype, jnp.inexact):
            field = field.astype(jnp.float64)
        if apply_filters and self.plan.filter_ops:
            field = self.filter_sdf(state, field)
        ambient = jnp.asarray(self.plan.narrow_band_value, dtype=field.dtype)

        match self.plan.algorithm:
            case "marching-cubes":
                verts, v_valid, req_v, tris, t_valid, req_t = (
                    _extract_sparse_marching_cubes(
                        state,
                        field,
                        self.plan.iso_value,
                        self.plan.vertex_capacity,
                        self.plan.triangle_capacity,
                        ambient,
                        self.plan.boundary_mode,
                    )
                )
            case "dual-contouring":
                verts, v_valid, req_v, tris, t_valid, req_t = (
                    _extract_sparse_dual_contouring(
                        state,
                        field,
                        self.plan.iso_value,
                        self.plan.vertex_capacity,
                        self.plan.triangle_capacity,
                        self.plan.qef_regularization,
                        ambient,
                        self.plan.boundary_mode,
                    )
                )
            case unreachable:
                assert_never(unreachable)

        v_overflow = req_v > jnp.asarray(self.plan.vertex_capacity, dtype=jnp.int32)
        t_overflow = req_t > jnp.asarray(self.plan.triangle_capacity, dtype=jnp.int32)
        cap_ok = (~v_overflow) & (~t_overflow)
        smoothed = _taubin_smooth(
            verts,
            tris,
            t_valid,
            v_valid,
            iterations=self.plan.smoothing_iterations,
            taubin_lambda=self.plan.taubin_lambda,
            taubin_mu=self.plan.taubin_mu,
        )
        normals = _area_weighted_vertex_normals(smoothed, tris, t_valid, v_valid)
        finite = jnp.all(
            jnp.where(v_valid[:, None], jnp.isfinite(smoothed), True)
        ) & jnp.all(jnp.where(v_valid[:, None], jnp.isfinite(normals), True))
        return ExtractedSurfaceMesh(
            vertices=smoothed,
            vertex_normals=normals,
            vertex_valid=v_valid,
            triangles=tris,
            triangle_valid=t_valid,
            vertex_count=jnp.sum(v_valid, dtype=jnp.int32),
            required_vertices=req_v,
            triangle_count=jnp.sum(t_valid, dtype=jnp.int32),
            required_triangles=req_t,
            vertex_overflow=v_overflow,
            triangle_overflow=t_overflow,
            capacity_sufficient=cap_ok,
            finite=finite,
            successful=cap_ok & finite & state.successful,
            algorithm=self.plan.algorithm,
            plan_id=self.plan.plan_id,
        )

    @checked
    def extract_from_particles(
        self,
        state: HaloSparseBlockTopologyState,
        positions: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        anisotropy: YuTurkAnisotropyState | None = None,
    ) -> tuple[ExtractedSurfaceMesh, Array]:
        """Splat particles into sparse SDF, filter, extract MC/DC mesh, and smooth."""
        sdf = self.splat_particles(
            state, positions, active_mask=active_mask, anisotropy=anisotropy
        )
        filtered = self.filter_sdf(state, sdf) if self.plan.filter_ops else sdf
        mesh = self.extract_from_sdf(state, filtered, apply_filters=False)
        return mesh, filtered


# ---------------------------------------------------------------------------
# Ihmsen et al. (2012) Diffuse Fluid Particles (Spray / Foam / Bubble)
# ---------------------------------------------------------------------------


@final
class DiffuseFluidParticleState(StrictModule):
    """Fixed-capacity state for Ihmsen spray, foam, and bubble diffuse particles."""

    positions: Array
    velocities: Array
    lifetimes: Array
    regimes: Array
    active: Array
    spawned_total: Array
    overflow: Array
    plan_id: str = eqx.field(static=True)


@final
class DiffuseFluidParticlePlan(StrictModule, NonTrainableState):
    """Ihmsen et al. (2012) unified spray, foam, and air-bubble diffuse particle model."""

    capacity: int = eqx.field(static=True)
    min_trapped_air_velocity: float = eqx.field(static=True)
    max_trapped_air_velocity: float = eqx.field(static=True)
    min_wave_crest_curvature: float = eqx.field(static=True)
    max_wave_crest_curvature: float = eqx.field(static=True)
    min_kinetic_energy: float = eqx.field(static=True)
    max_kinetic_energy: float = eqx.field(static=True)
    trapped_air_rate: float = eqx.field(static=True)
    wave_crest_rate: float = eqx.field(static=True)
    base_lifetime: float = eqx.field(static=True)
    foam_half_band: float = eqx.field(static=True)
    buoyancy_factor: float = eqx.field(static=True)
    drag_factor: float = eqx.field(static=True)
    bubble_lifetime_decay: float = eqx.field(static=True)
    gravity: tuple[float, float, float] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        capacity: int,
        /,
        *,
        min_trapped_air_velocity: float = 5.0,
        max_trapped_air_velocity: float = 20.0,
        min_wave_crest_curvature: float = 2.0,
        max_wave_crest_curvature: float = 8.0,
        min_kinetic_energy: float = 5.0,
        max_kinetic_energy: float = 50.0,
        trapped_air_rate: float = 40.0,
        wave_crest_rate: float = 40.0,
        base_lifetime: float = 2.0,
        foam_half_band: float = 0.04,
        buoyancy_factor: float = 2.0,
        drag_factor: float = 4.0,
        bubble_lifetime_decay: float = 0.1,
        gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
    ) -> None:
        cap = _exact_int(capacity, "capacity", minimum=1)
        v_lo = _nonnegative_float(min_trapped_air_velocity, "min_trapped_air_velocity")
        v_hi = _positive_float(max_trapped_air_velocity, "max_trapped_air_velocity")
        if v_hi <= v_lo:
            raise ValueError(
                "max_trapped_air_velocity must exceed min_trapped_air_velocity."
            )
        k_lo = _nonnegative_float(min_wave_crest_curvature, "min_wave_crest_curvature")
        k_hi = _positive_float(max_wave_crest_curvature, "max_wave_crest_curvature")
        if k_hi <= k_lo:
            raise ValueError(
                "max_wave_crest_curvature must exceed min_wave_crest_curvature."
            )
        e_lo = _nonnegative_float(min_kinetic_energy, "min_kinetic_energy")
        e_hi = _positive_float(max_kinetic_energy, "max_kinetic_energy")
        if e_hi <= e_lo:
            raise ValueError("max_kinetic_energy must exceed min_kinetic_energy.")
        r_ta = _nonnegative_float(trapped_air_rate, "trapped_air_rate")
        r_wc = _nonnegative_float(wave_crest_rate, "wave_crest_rate")
        life = _positive_float(base_lifetime, "base_lifetime")
        band = _positive_float(foam_half_band, "foam_half_band")
        buoy = _nonnegative_float(buoyancy_factor, "buoyancy_factor")
        drag = _nonnegative_float(drag_factor, "drag_factor")
        b_dec = _nonnegative_float(bubble_lifetime_decay, "bubble_lifetime_decay")
        g_np = np.asarray(gravity, dtype=np.float64)
        if g_np.shape != (3,) or not np.all(np.isfinite(g_np)):
            raise ValueError("gravity must be a finite 3-vector.")
        grav = (float(g_np[0]), float(g_np[1]), float(g_np[2]))

        self.capacity = cap
        self.min_trapped_air_velocity = v_lo
        self.max_trapped_air_velocity = v_hi
        self.min_wave_crest_curvature = k_lo
        self.max_wave_crest_curvature = k_hi
        self.min_kinetic_energy = e_lo
        self.max_kinetic_energy = e_hi
        self.trapped_air_rate = r_ta
        self.wave_crest_rate = r_wc
        self.base_lifetime = life
        self.foam_half_band = band
        self.buoyancy_factor = buoy
        self.drag_factor = drag
        self.bubble_lifetime_decay = b_dec
        self.gravity = grav
        self.plan_id = canonical_fingerprint(
            {
                "kind": "diffuse-fluid-particle-plan",
                "capacity": cap,
                "min_trapped_air_velocity": v_lo,
                "max_trapped_air_velocity": v_hi,
                "min_wave_crest_curvature": k_lo,
                "max_wave_crest_curvature": k_hi,
                "min_kinetic_energy": e_lo,
                "max_kinetic_energy": e_hi,
                "trapped_air_rate": r_ta,
                "wave_crest_rate": r_wc,
                "base_lifetime": life,
                "foam_half_band": band,
                "buoyancy_factor": buoy,
                "drag_factor": drag,
                "bubble_lifetime_decay": b_dec,
                "gravity": list(grav),
            }
        )

    def initial_state(
        self, /, *, dtype: DTypeLike = jnp.float64
    ) -> DiffuseFluidParticleState:
        """Allocate an empty fixed-capacity diffuse particle buffer."""
        return DiffuseFluidParticleState(
            positions=jnp.zeros((self.capacity, 3), dtype=dtype),
            velocities=jnp.zeros((self.capacity, 3), dtype=dtype),
            lifetimes=jnp.zeros((self.capacity,), dtype=dtype),
            regimes=jnp.full(
                (self.capacity,), int(DiffuseParticleRegime.INACTIVE), dtype=jnp.int32
            ),
            active=jnp.zeros((self.capacity,), dtype=jnp.bool_),
            spawned_total=jnp.asarray(0, dtype=jnp.int32),
            overflow=jnp.asarray(False, dtype=jnp.bool_),
            plan_id=self.plan_id,
        )

    def compute_spawn_potentials(
        self,
        fluid_velocities: ArrayLike,
        trapped_air_velocity_diff: ArrayLike,
        wave_crest_curvature: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        """Compute Ihmsen clamped potentials ``(I_ta, I_wc, I_k)`` and total potential."""
        vel = jnp.asarray(fluid_velocities)
        if vel.ndim != 2 or vel.shape[1] != 3:
            raise ValueError("fluid_velocities must have shape (count, 3).")
        if not jnp.issubdtype(vel.dtype, jnp.inexact):
            vel = vel.astype(jnp.float64)
        dtype = vel.dtype
        count = vel.shape[0]
        v_diff = jnp.asarray(trapped_air_velocity_diff, dtype=dtype)
        curv = jnp.asarray(wave_crest_curvature, dtype=dtype)
        if v_diff.shape != (count,) or curv.shape != (count,):
            raise ValueError(
                "trapped_air_velocity_diff and wave_crest_curvature must match particle count."
            )
        active = (
            jnp.ones((count,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)

        def clamp_potential(x: Array, lo: float, hi: float) -> Array:
            lo_a = jnp.asarray(lo, dtype=dtype)
            hi_a = jnp.asarray(hi, dtype=dtype)
            return jnp.clip((x - lo_a) / (hi_a - lo_a), zero, one)

        kinetic = jnp.asarray(0.5, dtype=dtype) * jnp.sum(vel * vel, axis=-1)
        i_ta = jnp.where(
            active,
            clamp_potential(
                v_diff, self.min_trapped_air_velocity, self.max_trapped_air_velocity
            ),
            zero,
        )
        i_wc = jnp.where(
            active,
            clamp_potential(
                curv, self.min_wave_crest_curvature, self.max_wave_crest_curvature
            ),
            zero,
        )
        i_k = jnp.where(
            active,
            clamp_potential(kinetic, self.min_kinetic_energy, self.max_kinetic_energy),
            zero,
        )
        combined = i_k * (
            jnp.asarray(self.trapped_air_rate, dtype=dtype) * i_ta
            + jnp.asarray(self.wave_crest_rate, dtype=dtype) * i_wc
        )
        return i_ta, i_wc, i_k, combined

    @checked
    def spawn(
        self,
        state: DiffuseFluidParticleState,
        fluid_positions: ArrayLike,
        fluid_velocities: ArrayLike,
        spawn_rates: ArrayLike,
        dt: ArrayLike,
        key: PRNGKey,
        /,
        *,
        fluid_radius: ArrayLike = 0.05,
        active_mask: ArrayLike | None = None,
    ) -> DiffuseFluidParticleState:
        """Spawn diffuse particles from active fluid emitters into inactive fixed-capacity slots."""
        if state.plan_id != self.plan_id:
            raise ValueError("state belongs to another DiffuseFluidParticlePlan.")
        pos = jnp.asarray(fluid_positions)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError("fluid_positions must have shape (count, 3).")
        dtype = state.positions.dtype
        pos = pos.astype(dtype)
        vel = jnp.asarray(fluid_velocities, dtype=dtype)
        rates = jnp.asarray(spawn_rates, dtype=dtype)
        if vel.shape != pos.shape or rates.shape != (pos.shape[0],):
            raise ValueError(
                "fluid_velocities and spawn_rates must match fluid_positions."
            )
        step = jnp.asarray(dt, dtype=dtype)
        if step.shape != ():
            raise ValueError("dt must be a scalar.")
        zero = jnp.asarray(0.0, dtype=dtype)
        r_raw = jnp.asarray(fluid_radius, dtype=dtype)
        if r_raw.shape != ():
            raise ValueError("fluid_radius must be a scalar.")
        r_jitter = jnp.maximum(r_raw, zero)
        f_active = (
            jnp.ones((pos.shape[0],), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        key_u, key_j = jax.random.split(key, 2)
        expected = jnp.where(
            f_active,
            jnp.maximum(rates * step, jnp.asarray(0.0, dtype=dtype)),
            jnp.asarray(0.0, dtype=dtype),
        )
        u_draw = jax.random.uniform(key_u, shape=(pos.shape[0],), dtype=dtype)
        # Stochastic Bernoulli-plus-integer count capped at 1 new particle per emitter per call
        # so fixed-shape JAX packing requires zero dynamic scatter allocations.
        spawn_flag = f_active & (
            (expected >= jnp.asarray(1.0, dtype=dtype)) | (u_draw < expected)
        )
        requested = jnp.sum(spawn_flag, dtype=jnp.int32)
        free_mask = ~state.active
        available = jnp.sum(free_mask, dtype=jnp.int32)
        admitted = jnp.minimum(requested, available)
        overflow = requested > available

        src_indices = jnp.nonzero(spawn_flag, size=self.capacity, fill_value=0)[0]
        dst_indices = jnp.nonzero(free_mask, size=self.capacity, fill_value=0)[0]
        write_valid = jnp.arange(self.capacity, dtype=jnp.int32) < admitted

        jitter = jax.random.normal(key_j, shape=(self.capacity, 3), dtype=dtype) * (
            jnp.asarray(0.5, dtype=dtype) * r_jitter
        )
        new_pos = pos[src_indices] + jitter
        new_vel = vel[src_indices]
        new_life = jnp.full(
            (self.capacity,), jnp.asarray(self.base_lifetime, dtype=dtype), dtype=dtype
        )
        new_regime = jnp.full(
            (self.capacity,), int(DiffuseParticleRegime.FOAM), dtype=jnp.int32
        )

        # Route invalid entries to a scratch sink slot so existing active slots are untouched.
        sink = jnp.asarray(self.capacity, dtype=jnp.int32)
        targets = jnp.where(write_valid, dst_indices.astype(jnp.int32), sink)

        pos_buf = jnp.concatenate(
            (state.positions, jnp.zeros((1, 3), dtype=dtype)), axis=0
        )
        vel_buf = jnp.concatenate(
            (state.velocities, jnp.zeros((1, 3), dtype=dtype)), axis=0
        )
        life_buf = jnp.concatenate(
            (state.lifetimes, jnp.zeros((1,), dtype=dtype)), axis=0
        )
        reg_buf = jnp.concatenate(
            (state.regimes, jnp.zeros((1,), dtype=jnp.int32)), axis=0
        )
        act_buf = jnp.concatenate(
            (state.active, jnp.zeros((1,), dtype=jnp.bool_)), axis=0
        )

        pos_buf = pos_buf.at[targets].set(new_pos)
        vel_buf = vel_buf.at[targets].set(new_vel)
        life_buf = life_buf.at[targets].set(new_life)
        reg_buf = reg_buf.at[targets].set(new_regime)
        act_buf = act_buf.at[targets].set(jnp.ones((self.capacity,), dtype=jnp.bool_))

        return DiffuseFluidParticleState(
            positions=pos_buf[: self.capacity],
            velocities=vel_buf[: self.capacity],
            lifetimes=life_buf[: self.capacity],
            regimes=reg_buf[: self.capacity],
            active=act_buf[: self.capacity],
            spawned_total=state.spawned_total + admitted,
            overflow=state.overflow | overflow,
            plan_id=self.plan_id,
        )

    @checked
    def step(
        self,
        state: DiffuseFluidParticleState,
        fluid_velocity_at_diffuse: ArrayLike,
        fluid_sdf_at_diffuse: ArrayLike,
        dt: ArrayLike,
        /,
    ) -> DiffuseFluidParticleState:
        """Advance spray (ballistic), foam (fluid-advected), and bubble (buoyant+drag) regimes."""
        if state.plan_id != self.plan_id:
            raise ValueError("state belongs to another DiffuseFluidParticlePlan.")
        dtype = state.positions.dtype
        u_fluid = jnp.asarray(fluid_velocity_at_diffuse, dtype=dtype)
        sdf = jnp.asarray(fluid_sdf_at_diffuse, dtype=dtype)
        if u_fluid.shape != (self.capacity, 3) or sdf.shape != (self.capacity,):
            raise ValueError(
                f"fluid_velocity_at_diffuse must have shape ({self.capacity}, 3) and "
                f"fluid_sdf_at_diffuse must have shape ({self.capacity},)."
            )
        step = jnp.asarray(dt, dtype=dtype)
        if step.shape != ():
            raise ValueError("dt must be a scalar.")

        zero = jnp.asarray(0.0, dtype=dtype)
        band = jnp.asarray(self.foam_half_band, dtype=dtype)
        grav = jnp.asarray(self.gravity, dtype=dtype)[None, :]
        k_b = jnp.asarray(self.buoyancy_factor, dtype=dtype)
        k_d = jnp.asarray(self.drag_factor, dtype=dtype)
        b_dec = jnp.asarray(self.bubble_lifetime_decay, dtype=dtype)

        is_spray = state.active & (sdf > band)
        is_bubble = state.active & (sdf < -band)
        is_foam = state.active & (~is_spray) & (~is_bubble)

        # 3-regime velocity & position integration (Ihmsen et al. 2012 Eqs. 9-11)
        vel_spray = state.velocities + step * grav
        pos_spray = state.positions + step * vel_spray

        vel_foam = u_fluid
        pos_foam = state.positions + step * u_fluid

        vel_bubble = state.velocities + step * (
            -k_b * grav + k_d * (u_fluid - state.velocities)
        )
        pos_bubble = state.positions + step * vel_bubble

        next_vel = jnp.where(
            is_spray[:, None],
            vel_spray,
            jnp.where(
                is_bubble[:, None],
                vel_bubble,
                jnp.where(is_foam[:, None], vel_foam, zero),
            ),
        )
        next_pos = jnp.where(
            is_spray[:, None],
            pos_spray,
            jnp.where(
                is_bubble[:, None],
                pos_bubble,
                jnp.where(is_foam[:, None], pos_foam, state.positions),
            ),
        )
        decay = jnp.where(is_bubble, b_dec * step, step)
        next_life = jnp.where(
            state.active, jnp.maximum(state.lifetimes - decay, zero), zero
        )
        next_active = state.active & (next_life > zero)
        next_regimes = jnp.where(
            ~next_active,
            jnp.asarray(int(DiffuseParticleRegime.INACTIVE), dtype=jnp.int32),
            jnp.where(
                is_spray,
                jnp.asarray(int(DiffuseParticleRegime.SPRAY), dtype=jnp.int32),
                jnp.where(
                    is_bubble,
                    jnp.asarray(int(DiffuseParticleRegime.BUBBLE), dtype=jnp.int32),
                    jnp.asarray(int(DiffuseParticleRegime.FOAM), dtype=jnp.int32),
                ),
            ),
        )
        return DiffuseFluidParticleState(
            positions=jnp.where(next_active[:, None], next_pos, zero),
            velocities=jnp.where(next_active[:, None], next_vel, zero),
            lifetimes=next_life,
            regimes=next_regimes,
            active=next_active,
            spawned_total=state.spawned_total,
            overflow=state.overflow,
            plan_id=self.plan_id,
        )


__all__ = [
    "DiffuseFluidParticlePlan",
    "DiffuseFluidParticleState",
    "DiffuseParticleKind",
    "DiffuseParticleRegime",
    "ExtractedSurfaceMesh",
    "IsosurfaceAlgorithm",
    "PreparedSparseIsosurfaceExtraction",
    "SDFFilterOp",
    "SparseIsosurfaceExtractionPlan",
    "YuTurkAnisotropyPlan",
    "YuTurkAnisotropyState",
]
