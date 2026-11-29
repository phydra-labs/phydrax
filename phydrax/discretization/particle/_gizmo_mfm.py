#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hopkins (2015) Meshless Finite-Mass (MFM) and Meshless Finite-Volume (MFV)."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...typing import parse
from ..finite_volume import HLLCFluxPlan, HLLDFluxPlan
from ._adaptive_smoothing import variable_h_number_density
from ._core import ParticleDiscretization
from ._moment_regularization import invert_regularized_moment_matrix
from ._pairwise import (
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy
from ._smoothing import AbstractSPHSmoothingKernel


GizmoPhysicsMode: TypeAlias = Literal["euler", "ideal-mhd", "glm-mhd"]
GizmoFluxMode: TypeAlias = Literal["mfm", "mfv"]


@final
class GizmoFaceGeometryState(StrictModule):
    """Effective particle volumes, regularized moment inverses, and oriented faces."""

    volume: Array
    moment_matrix: Array
    inverse_moment_matrix: Array
    face_area_vector: Array
    face_area_magnitude: Array
    face_normal: Array
    regularization_shift: Array
    successful: Array


@final
class GizmoEvaluationResult(StrictModule):
    """Conservative MFM/MFV rates and exact pairwise conservation ledger."""

    mass_rate: Array
    momentum_rate: Array
    total_energy_rate: Array
    magnetic_flux_rate: Array | None
    glm_rate: Array | None
    acceleration: Array
    internal_energy_rate: Array
    max_signal_speed: Array
    face_geometry: GizmoFaceGeometryState
    net_mass_rate: Array
    net_momentum_rate: Array
    net_energy_rate: Array
    net_magnetic_flux_rate: Array | None
    successful: Array


def _validate_gizmo_controls(
    gamma: float,
    quality_target: float,
    psi_1: float,
    psi_2: float,
    cleaning_speed: float,
    damping_rate: float,
    physics_mode: GizmoPhysicsMode,
    /,
) -> tuple[float, float, float, float, float, float, GizmoPhysicsMode]:
    g = float(gamma)
    q = float(quality_target)
    p1 = float(psi_1)
    p2 = float(psi_2)
    ch = float(cleaning_speed)
    damp = float(damping_rate)
    mode = parse(physics_mode, GizmoPhysicsMode, "physics_mode")
    if not isfinite(g) or g <= 1.0:
        raise ValueError("GIZMO plans require finite gamma > 1.0.")
    if not isfinite(q) or not (0.0 < q < 1.0):
        raise ValueError("quality_target must be finite and in (0, 1).")
    if not isfinite(p1) or p1 < 0.0 or not isfinite(p2) or not (0.0 <= p2 <= 0.5):
        raise ValueError("GIZMO slope limiter parameters psi_1 >= 0, psi_2 in [0, 0.5].")
    if not isfinite(ch) or ch <= 0.0 or not isfinite(damp) or damp < 0.0:
        raise ValueError(
            "GLM cleaning controls must be finite with ch > 0, damping >= 0."
        )
    return g, q, p1, p2, ch, damp, mode


@final
class GizmoMFMPlan(StrictModule, NonTrainableState):
    """Hopkins (2015) 2nd-order Godunov Lagrangian Meshless Finite-Mass (MFM) plan."""

    gamma: float = eqx.field(static=True)
    physics_mode: GizmoPhysicsMode = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    use_dual_limiter: bool = eqx.field(static=True)
    psi_1: float = eqx.field(static=True)
    psi_2: float = eqx.field(static=True)
    cleaning_speed: float = eqx.field(static=True)
    damping_rate: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        physics_mode: GizmoPhysicsMode = "euler",
        quality_target: float = 0.1,
        use_dual_limiter: bool = True,
        psi_1: float = 0.5,
        psi_2: float = 0.25,
        cleaning_speed: float = 1.0,
        damping_rate: float = 0.1,
    ) -> None:
        g, q, p1, p2, ch, damp, mode = _validate_gizmo_controls(
            gamma,
            quality_target,
            psi_1,
            psi_2,
            cleaning_speed,
            damping_rate,
            physics_mode,
        )
        dual = bool(use_dual_limiter)
        self.gamma = g
        self.physics_mode = mode
        self.quality_target = q
        self.use_dual_limiter = dual
        self.psi_1 = p1
        self.psi_2 = p2
        self.cleaning_speed = ch
        self.damping_rate = damp
        self.plan_id = canonical_fingerprint(
            {
                "kind": "gizmo-mfm-plan",
                "gamma": g,
                "physics_mode": mode,
                "quality_target": q,
                "use_dual_limiter": dual,
                "psi_1": p1,
                "psi_2": p2,
                "cleaning_speed": ch,
                "damping_rate": damp,
            }
        )


@final
class GizmoMFVPlan(StrictModule, NonTrainableState):
    """Hopkins (2015) 2nd-order Godunov Meshless Finite-Volume (MFV) plan."""

    gamma: float = eqx.field(static=True)
    physics_mode: GizmoPhysicsMode = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    use_dual_limiter: bool = eqx.field(static=True)
    psi_1: float = eqx.field(static=True)
    psi_2: float = eqx.field(static=True)
    cleaning_speed: float = eqx.field(static=True)
    damping_rate: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gamma: float = 5.0 / 3.0,
        physics_mode: GizmoPhysicsMode = "euler",
        quality_target: float = 0.1,
        use_dual_limiter: bool = True,
        psi_1: float = 0.5,
        psi_2: float = 0.25,
        cleaning_speed: float = 1.0,
        damping_rate: float = 0.1,
    ) -> None:
        g, q, p1, p2, ch, damp, mode = _validate_gizmo_controls(
            gamma,
            quality_target,
            psi_1,
            psi_2,
            cleaning_speed,
            damping_rate,
            physics_mode,
        )
        dual = bool(use_dual_limiter)
        self.gamma = g
        self.physics_mode = mode
        self.quality_target = q
        self.use_dual_limiter = dual
        self.psi_1 = p1
        self.psi_2 = p2
        self.cleaning_speed = ch
        self.damping_rate = damp
        self.plan_id = canonical_fingerprint(
            {
                "kind": "gizmo-mfv-plan",
                "gamma": g,
                "physics_mode": mode,
                "quality_target": q,
                "use_dual_limiter": dual,
                "psi_1": p1,
                "psi_2": p2,
                "cleaning_speed": ch,
                "damping_rate": damp,
            }
        )


def _resolve_h(smoothing_length: ArrayLike, capacity: int, dtype: jnp.dtype, /) -> Array:
    h_raw = jnp.asarray(smoothing_length, dtype=dtype)
    if h_raw.ndim == 0:
        return jnp.full((capacity,), h_raw, dtype=dtype)
    if h_raw.shape == (capacity,):
        return h_raw
    raise ValueError("smoothing_length must be scalar or shape (particles,).")


def _active_pairs(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    h: Array,
    /,
) -> Array:
    left = pairs.left_indices
    right = pairs.right_indices
    active = particles.active_mask
    support = jnp.asarray(kernel.support_factor, dtype=h.dtype) * jnp.maximum(
        h[left], h[right]
    )
    return (
        pairs.valid
        & geometry.valid
        & active[left]
        & active[right]
        & (geometry.distance < support)
    )


def gizmo_face_geometry(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    execution: ParticleExecutionPolicy,
    /,
    *,
    quality_target: float = 0.1,
) -> GizmoFaceGeometryState:
    """Build smooth cubic-ridge regularized GIZMO moment inverses and face areas."""
    if (
        isinstance(quality_target, bool)
        or not isinstance(quality_target, (int, float))
        or not isfinite(quality_target)
        or not (0.0 < quality_target < 1.0)
    ):
        raise ValueError("quality_target must be finite and in (0, 1).")
    dtype = geometry.displacement.dtype
    h = _resolve_h(smoothing_length, particles.capacity, dtype)
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)

    num_density = variable_h_number_density(
        particles, pairs, geometry, kernel, h, execution
    )
    safe_n = jnp.where(active & (num_density > zero), num_density, one)
    volume = jnp.where(active, one / safe_n, zero)

    w_left = kernel.value(geometry.distance, h[left])
    w_right = kernel.value(geometry.distance, h[right])
    # x_ji = r_j - r_i = -displacement; symmetric outer product (x_ji otimes x_ji).
    x_ji = -geometry.displacement
    outer = x_ji[:, :, None] * x_ji[:, None, :]
    moment = scatter_pair_sum(
        pairs,
        w_left[:, None, None] * outer,
        w_right[:, None, None] * outer,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    inv_res = invert_regularized_moment_matrix(moment, quality_target=quality_target)
    inv_e = inv_res.inverse

    # Hopkins (2015) Eq. (18): A_ij = V_i (E_i^-1 x_ji) W_ij + V_j (E_j^-1 x_ji) W_ji.
    psi_left = (volume[left] * w_left)[:, None] * contract(
        "pab,pb->pa", inv_e[left], x_ji
    )
    psi_right = (volume[right] * w_right)[:, None] * contract(
        "pab,pb->pa", inv_e[right], x_ji
    )
    face_area = jnp.where(valid[:, None], psi_left + psi_right, zero)
    area_sq = jnp.sum(face_area * face_area, axis=-1)
    positive = valid & (area_sq > zero)
    area_mag = jnp.where(
        positive,
        jnp.sqrt(jnp.where(positive, area_sq, one)),
        zero,
    )
    safe_mag = jnp.where(positive, area_mag, one)
    face_normal = jnp.where(positive[:, None], face_area / safe_mag[:, None], zero)
    successful = jnp.where(active, inv_res.successful, jnp.asarray(True, dtype=jnp.bool_))
    return GizmoFaceGeometryState(
        volume=volume,
        moment_matrix=moment,
        inverse_moment_matrix=inv_e,
        face_area_vector=face_area,
        face_area_magnitude=area_mag,
        face_normal=face_normal,
        regularization_shift=inv_res.regularization.shift,
        successful=successful,
    )


def _cell_neighbor_limiter(
    primitive: Array,
    gradients: Array,
    dx_left: Array,
    dx_right: Array,
    pairs: ParticlePairRelation,
    valid: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Hopkins (2015) Eq. (29) cell-centered neighbor min/max slope limiter."""
    count, comp = primitive.shape
    dtype = primitive.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    self_idx = jnp.arange(count, dtype=left.dtype)
    all_idx = jnp.concatenate((self_idx, left, right), axis=0)

    diff_lr = jnp.where(valid[:, None], primitive[right] - primitive[left], zero)
    diff_rl = -diff_lr
    all_diffs = jnp.concatenate(
        (jnp.zeros((count, comp), dtype=dtype), diff_lr, diff_rl), axis=0
    )
    max_diff = jnp.maximum(
        jax.ops.segment_max(all_diffs, all_idx, num_segments=count), zero
    )
    min_diff = jnp.minimum(
        jax.ops.segment_min(all_diffs, all_idx, num_segments=count), zero
    )

    delta_l = contract("pcd,pd->pc", gradients[left], dx_left)
    delta_r = contract("pcd,pd->pc", gradients[right], dx_right)

    def pair_ratio(delta: Array, idx: Array) -> Array:
        pos = valid[:, None] & (delta > zero)
        neg = valid[:, None] & (delta < zero)
        safe_d = jnp.where(pos | neg, delta, one)
        r_pos = jnp.minimum(one, max_diff[idx] / safe_d)
        r_neg = jnp.minimum(one, min_diff[idx] / safe_d)
        return jnp.where(pos, r_pos, jnp.where(neg, r_neg, one))

    alpha_l = pair_ratio(delta_l, left)
    alpha_r = pair_ratio(delta_r, right)
    all_alpha = jnp.concatenate(
        (jnp.ones((count, comp), dtype=dtype), alpha_l, alpha_r), axis=0
    )
    alpha_cell = jnp.clip(
        jax.ops.segment_min(all_alpha, all_idx, num_segments=count), zero, one
    )
    return alpha_cell[:, :, None] * gradients, primitive + min_diff, primitive + max_diff


def _pairwise_face_limiter(
    q_i: Array,
    q_j: Array,
    q_i_min: Array,
    q_i_max: Array,
    q_j_min: Array,
    q_j_max: Array,
    q_l_raw: Array,
    q_r_raw: Array,
    face_frac_l: Array,
    psi_1: float,
    psi_2: float,
    /,
) -> tuple[Array, Array]:
    """Hopkins (2015) Appendix B pairwise face monotonicity limiter."""
    dtype = q_i.dtype
    delta = q_j - q_i
    q_bar = q_i + face_frac_l[:, None] * delta
    p1 = jnp.asarray(psi_1, dtype=dtype)
    p2 = jnp.asarray(psi_2, dtype=dtype)
    increasing = q_i <= q_j

    # When q_i <= q_j:
    #   q_l in [max(q_i_min, q_i - psi_1 * delta), min(q_bar + psi_2 * delta, q_j)]
    #   q_r in [max(q_bar - psi_2 * delta, q_i), min(q_j_max, q_j + psi_1 * delta)]
    l_lo_inc = jnp.maximum(q_i_min, q_i - p1 * delta)
    l_hi_inc = jnp.minimum(q_bar + p2 * delta, q_j)
    l_lo_dec = jnp.maximum(q_bar + p2 * delta, q_j)
    l_hi_dec = jnp.minimum(q_i_max, q_i - p1 * delta)
    q_l = jnp.where(
        increasing,
        jnp.clip(q_l_raw, l_lo_inc, l_hi_inc),
        jnp.clip(q_l_raw, l_lo_dec, l_hi_dec),
    )

    r_lo_inc = jnp.maximum(q_bar - p2 * delta, q_i)
    r_hi_inc = jnp.minimum(q_j_max, q_j + p1 * delta)
    r_lo_dec = jnp.maximum(q_j_min, q_j + p1 * delta)
    r_hi_dec = jnp.minimum(q_bar - p2 * delta, q_i)
    q_r = jnp.where(
        increasing,
        jnp.clip(q_r_raw, r_lo_inc, r_hi_inc),
        jnp.clip(q_r_raw, r_lo_dec, r_hi_dec),
    )
    return q_l, q_r


def gizmo_limited_face_states(
    particles: ParticleDiscretization,
    primitive: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    face_geometry: GizmoFaceGeometryState,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    use_dual_limiter: bool = True,
    psi_1: float = 0.5,
    psi_2: float = 0.25,
) -> tuple[Array, Array, Array]:
    """Reconstruct dual-limited (cell + pairwise face) 2nd-order primitive face states."""
    prim = jnp.asarray(primitive)
    dtype = prim.dtype
    if prim.ndim != 2 or prim.shape[0] != particles.capacity:
        raise ValueError("primitive must have shape (particles, components).")
    h = _resolve_h(smoothing_length, particles.capacity, dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    w_left = kernel.value(geometry.distance, h[left])
    w_right = kernel.value(geometry.distance, h[right])
    x_ji = -geometry.displacement
    diff_ji = prim[right] - prim[left]
    # Least-squares RHS: sum_j (q_j - q_i) otimes (x_j - x_i) W_ij.
    rhs_left = w_left[:, None, None] * (diff_ji[:, :, None] * x_ji[:, None, :])
    rhs_right = w_right[:, None, None] * (diff_ji[:, :, None] * x_ji[:, None, :])
    rhs = scatter_pair_sum(
        pairs,
        rhs_left,
        rhs_right,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    raw_grad = contract("ncb,nba->nca", rhs, face_geometry.inverse_moment_matrix)
    raw_grad = jnp.where(particles.active_mask[:, None, None], raw_grad, zero)

    h_sum = jnp.maximum(h[left] + h[right], jnp.finfo(dtype).tiny)
    frac_l = h[left] / h_sum
    frac_r = one - frac_l
    dx_left = frac_l[:, None] * x_ji
    dx_right = -frac_r[:, None] * x_ji

    if use_dual_limiter:
        limited_grad, q_min, q_max = _cell_neighbor_limiter(
            prim, raw_grad, dx_left, dx_right, pairs, valid
        )
        q_l_raw = prim[left] + contract("pcd,pd->pc", limited_grad[left], dx_left)
        q_r_raw = prim[right] + contract("pcd,pd->pc", limited_grad[right], dx_right)
        q_l, q_r = _pairwise_face_limiter(
            prim[left],
            prim[right],
            q_min[left],
            q_max[left],
            q_min[right],
            q_max[right],
            q_l_raw,
            q_r_raw,
            frac_l,
            psi_1,
            psi_2,
        )
    else:
        limited_grad = raw_grad
        q_l = prim[left] + contract("pcd,pd->pc", raw_grad[left], dx_left)
        q_r = prim[right] + contract("pcd,pd->pc", raw_grad[right], dx_right)

    q_l = jnp.where(valid[:, None], q_l, prim[left])
    q_r = jnp.where(valid[:, None], q_r, prim[right])
    return q_l, q_r, limited_grad


def _orthonormal_frame_3d(normal_3d: Array, /) -> Array:
    """Build right-handed orthonormal 3x3 frame rows (n, t1, t2) for batched 3D normals."""
    dtype = normal_3d.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    norm_sq = jnp.sum(normal_3d * normal_3d, axis=-1)
    pos = norm_sq > jnp.asarray(0.0, dtype=dtype)
    default_n = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0], dtype=dtype), normal_3d.shape
    )
    n_unit = jnp.where(
        pos[:, None],
        normal_3d / jnp.sqrt(jnp.where(pos, norm_sq, one))[:, None],
        default_n,
    )
    seed = jax.nn.one_hot(jnp.argmin(jnp.abs(n_unit), axis=-1), 3, dtype=dtype)
    t1_raw = jnp.cross(seed, n_unit)
    t1_norm = jnp.sqrt(
        jnp.maximum(jnp.sum(t1_raw * t1_raw, axis=-1), jnp.finfo(dtype).tiny)
    )
    t1 = t1_raw / t1_norm[:, None]
    t2 = jnp.cross(n_unit, t1)
    return jnp.stack((n_unit, t1, t2), axis=-2)


def _embed_vector_3d(vec: Array, /) -> Array:
    dim = vec.shape[-1]
    if dim == 3:
        return vec
    pad = jnp.zeros(vec.shape[:-1] + (3 - dim,), dtype=vec.dtype)
    return jnp.concatenate((vec, pad), axis=-1)


def _fast_magnetosonic_speed(
    density: Array,
    pressure: Array,
    magnetic_rot: Array,
    gamma: float,
    /,
) -> Array:
    """AD-safe fast magnetosonic speed along axis 0 in the rotated face frame."""
    dtype = density.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    cs_sq = jnp.asarray(gamma, dtype=dtype) * pressure / density
    va_sq = jnp.sum(magnetic_rot * magnetic_rot, axis=-1) / density
    van_sq = (magnetic_rot[:, 0] * magnetic_rot[:, 0]) / density
    total = cs_sq + va_sq
    disc = total * total - four * cs_sq * van_sq
    disc_pos = disc > zero
    sqrt_disc = jnp.where(disc_pos, jnp.sqrt(jnp.where(disc_pos, disc, one)), zero)
    cf_sq = half * (total + sqrt_disc)
    cf_pos = cf_sq > zero
    return jnp.where(cf_pos, jnp.sqrt(jnp.where(cf_pos, cf_sq, one)), zero)


def _euler_pair_flux(
    flux_mode: GizmoFluxMode,
    gamma: float,
    dim: int,
    q_l: Array,
    q_r: Array,
    v_face: Array,
    face_normal: Array,
    has_area: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate exact moving-face HLLC flux for Euler MFM (zero mass flux) or MFV."""
    from ...equations import EulerSystem, IdealGasMaterial

    dtype = q_l.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    euler = EulerSystem(dim, material=IdealGasMaterial(gamma))
    e0 = jnp.zeros((dim,), dtype=dtype).at[0].set(one)
    safe_n = jnp.where(has_area[:, None], face_normal, e0[None, :])

    rho_l = jnp.maximum(q_l[:, 0], jnp.finfo(dtype).tiny)
    rho_r = jnp.maximum(q_r[:, 0], jnp.finfo(dtype).tiny)
    vel_l = q_l[:, 1 : 1 + dim]
    vel_r = q_r[:, 1 : 1 + dim]
    p_l = jnp.maximum(q_l[:, 1 + dim], jnp.finfo(dtype).tiny)
    p_r = jnp.maximum(q_r[:, 1 + dim], jnp.finfo(dtype).tiny)

    prim_l = jnp.concatenate((rho_l[:, None], vel_l, p_l[:, None]), axis=-1)
    prim_r = jnp.concatenate((rho_r[:, None], vel_r, p_r[:, None]), axis=-1)
    u_l = euler.primitive_to_conserved(prim_l)
    u_r = euler.primitive_to_conserved(prim_r)

    match flux_mode:
        case "mfm":
            vn_l = jnp.sum(vel_l * safe_n, axis=-1)
            vn_r = jnp.sum(vel_r * safe_n, axis=-1)
            s_l, s_r = euler.normal_signal_bounds(u_l, u_r, safe_n)
            denom = rho_l * (s_l - vn_l) - rho_r * (s_r - vn_r)
            safe_denom = jnp.where(
                jnp.abs(denom) > jnp.asarray(1e-14, dtype=dtype), denom, one
            )
            s_star = (
                p_r - p_l + rho_l * vn_l * (s_l - vn_l) - rho_r * vn_r * (s_r - vn_r)
            ) / safe_denom
            p_star = half * (
                p_l
                + rho_l * (s_l - vn_l) * (s_star - vn_l)
                + p_r
                + rho_r * (s_r - vn_r) * (s_star - vn_r)
            )
            p_star = jnp.maximum(p_star, zero)
            f_mass = jnp.zeros_like(p_star)
            f_mom = p_star[:, None] * safe_n
            f_energy = p_star * s_star
            max_speed = jnp.maximum(jnp.abs(s_l - s_star), jnp.abs(s_r - s_star))
            return f_mass, f_mom, f_energy, s_star, max_speed
        case "mfv":
            w_n = jnp.sum(v_face * safe_n, axis=-1)
            hllc = HLLCFluxPlan().normal_ale_face_flux(euler, u_l, u_r, safe_n, w_n)
            flux = hllc.normal_flux
            return (
                flux[:, 0],
                flux[:, 1 : 1 + dim],
                flux[:, 1 + dim],
                w_n,
                hllc.max_speed,
            )
        case unknown:
            assert_never(unknown)


def _mhd_pair_flux(
    flux_mode: GizmoFluxMode,
    physics_mode: GizmoPhysicsMode,
    gamma: float,
    cleaning_speed: float,
    damping_rate: float,
    dim: int,
    q_l: Array,
    q_r: Array,
    v_face: Array,
    face_normal: Array,
    has_area: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array | None, Array, Array]:
    """Evaluate arbitrary-normal moving-face HLLD (+ Tricco-Price GLM) flux."""
    from ...equations import GLMIdealMHDSystem, IdealGasMaterial, IdealMHDSystem

    dtype = q_l.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    ideal_mhd = IdealMHDSystem(3, material=IdealGasMaterial(gamma))

    rho_l = jnp.maximum(q_l[:, 0], jnp.finfo(dtype).tiny)
    rho_r = jnp.maximum(q_r[:, 0], jnp.finfo(dtype).tiny)
    vel_l_3d = _embed_vector_3d(q_l[:, 1 : 1 + dim])
    vel_r_3d = _embed_vector_3d(q_r[:, 1 : 1 + dim])
    p_l = jnp.maximum(q_l[:, 1 + dim], jnp.finfo(dtype).tiny)
    p_r = jnp.maximum(q_r[:, 1 + dim], jnp.finfo(dtype).tiny)
    b_l = q_l[:, 2 + dim : 5 + dim]
    b_r = q_r[:, 2 + dim : 5 + dim]

    n_3d = _embed_vector_3d(face_normal)
    frame = _orthonormal_frame_3d(jnp.where(has_area[:, None], n_3d, zero))
    v_face_3d = _embed_vector_3d(v_face)

    # Rotate velocities (boosted to moving face frame) and magnetic fields into frame.
    v_l_rot = contract("pab,pb->pa", frame, vel_l_3d - v_face_3d)
    v_r_rot = contract("pab,pb->pa", frame, vel_r_3d - v_face_3d)
    b_l_rot = contract("pab,pb->pa", frame, b_l)
    b_r_rot = contract("pab,pb->pa", frame, b_r)

    if physics_mode == "glm-mhd":
        glm = GLMIdealMHDSystem(
            3,
            material=IdealGasMaterial(gamma),
            cleaning_speed=cleaning_speed,
            damping_rate=damping_rate,
            cleaning_formulation="tricco-price",
        )
        psi_l = q_l[:, 5 + dim]
        psi_r = q_r[:, 5 + dim]
        state_l_9 = jnp.concatenate(
            (
                ideal_mhd.primitive_to_conserved(
                    jnp.concatenate(
                        (rho_l[:, None], v_l_rot, p_l[:, None], b_l_rot), axis=-1
                    )
                ),
                psi_l[:, None],
            ),
            axis=-1,
        )
        state_r_9 = jnp.concatenate(
            (
                ideal_mhd.primitive_to_conserved(
                    jnp.concatenate(
                        (rho_r[:, None], v_r_rot, p_r[:, None], b_r_rot), axis=-1
                    )
                ),
                psi_r[:, None],
            ),
            axis=-1,
        )
        psi_star, bn_star = glm.cleaning_interface_flux(state_l_9, state_r_9, 0)
        f_glm: Array | None = jnp.asarray(cleaning_speed, dtype=dtype) * bn_star
    else:
        bn_star = half * (b_l_rot[:, 0] + b_r_rot[:, 0])
        psi_star = jnp.zeros_like(bn_star)
        f_glm = None

    b_l_rot = b_l_rot.at[:, 0].set(bn_star)
    b_r_rot = b_r_rot.at[:, 0].set(bn_star)

    # For MFM, boost further to the HLLD contact speed S_M so mass flux is zero.
    if flux_mode == "mfm":
        cf_l = _fast_magnetosonic_speed(rho_l, p_l, b_l_rot, gamma)
        cf_r = _fast_magnetosonic_speed(rho_r, p_r, b_r_rot, gamma)
        vn_l = v_l_rot[:, 0]
        vn_r = v_r_rot[:, 0]
        s_l = jnp.minimum(vn_l - cf_l, vn_r - cf_r)
        s_r = jnp.maximum(vn_l + cf_l, vn_r + cf_r)
        pt_l = p_l + half * jnp.sum(b_l_rot * b_l_rot, axis=-1)
        pt_r = p_r + half * jnp.sum(b_r_rot * b_r_rot, axis=-1)
        denom = rho_r * (s_r - vn_r) - rho_l * (s_l - vn_l)
        safe_denom = jnp.where(
            jnp.abs(denom) > jnp.asarray(1e-14, dtype=dtype), denom, one
        )
        s_m = (
            rho_r * vn_r * (s_r - vn_r) - rho_l * vn_l * (s_l - vn_l) + pt_l - pt_r
        ) / safe_denom
        v_l_rot = v_l_rot.at[:, 0].add(-s_m)
        v_r_rot = v_r_rot.at[:, 0].add(-s_m)
        v_boost_3d = v_face_3d + s_m[:, None] * frame[:, 0, :]
    else:
        v_boost_3d = v_face_3d

    u_l_rot = ideal_mhd.primitive_to_conserved(
        jnp.concatenate((rho_l[:, None], v_l_rot, p_l[:, None], b_l_rot), axis=-1)
    )
    u_r_rot = ideal_mhd.primitive_to_conserved(
        jnp.concatenate((rho_r[:, None], v_r_rot, p_r[:, None], b_r_rot), axis=-1)
    )
    hlld = HLLDFluxPlan().face_flux(ideal_mhd, u_l_rot, u_r_rot, 0)
    f_rot = hlld.normal_flux

    f_mass = zero * f_rot[:, 0] if flux_mode == "mfm" else f_rot[:, 0]
    f_mom_prime_3d = contract("pba,pb->pa", frame, f_rot[:, 1:4])
    f_mom_3d = f_mom_prime_3d + f_mass[:, None] * v_boost_3d
    f_energy = (
        f_rot[:, 4]
        + jnp.sum(f_mom_prime_3d * v_boost_3d, axis=-1)
        + half * f_mass * jnp.sum(v_boost_3d * v_boost_3d, axis=-1)
    )
    f_b_rot = f_rot[:, 5:8].at[:, 0].add(psi_star)
    f_b_prime_3d = contract("pba,pb->pa", frame, f_b_rot)
    # Exact ALE induction boost F_{B,ALE} = F_B' - B_n^* w preserves uniform MHD
    # flow on arbitrary closed cells (sum A_k = 0) with exact pair conservation.
    f_mag_3d = f_b_prime_3d - bn_star[:, None] * v_boost_3d
    w_n = jnp.sum(v_boost_3d * frame[:, 0, :], axis=-1)
    max_speed = jnp.maximum(
        hlld.max_speed,
        jnp.asarray(cleaning_speed, dtype=dtype) if physics_mode == "glm-mhd" else zero,
    )
    return f_mass, f_mom_3d[:, :dim], f_energy, f_mag_3d, f_glm, w_n, max_speed


def _assemble_primitive_matrix(
    physics_mode: GizmoPhysicsMode,
    capacity: int,
    dim: int,
    rho: Array,
    vel: Array,
    pres: Array,
    magnetic_field: ArrayLike | None,
    glm_scalar: ArrayLike | None,
    /,
) -> Array:
    dtype = rho.dtype
    base = jnp.concatenate((rho[:, None], vel, pres[:, None]), axis=-1)
    match physics_mode:
        case "euler":
            return base
        case "ideal-mhd":
            if magnetic_field is None:
                raise ValueError(
                    "ideal-mhd mode requires magnetic_field of shape (particles, 3)."
                )
            mag = jnp.asarray(magnetic_field, dtype=dtype)
            if mag.shape != (capacity, 3):
                raise ValueError("magnetic_field must have shape (particles, 3).")
            return jnp.concatenate((base, mag), axis=-1)
        case "glm-mhd":
            if magnetic_field is None or glm_scalar is None:
                raise ValueError(
                    "glm-mhd mode requires magnetic_field (particles, 3) and glm_scalar (particles,)."
                )
            mag = jnp.asarray(magnetic_field, dtype=dtype)
            psi = jnp.asarray(glm_scalar, dtype=dtype)
            if mag.shape != (capacity, 3) or psi.shape != (capacity,):
                raise ValueError(
                    "Invalid magnetic_field or glm_scalar shapes for glm-mhd."
                )
            return jnp.concatenate((base, mag, psi[:, None]), axis=-1)
        case unknown:
            assert_never(unknown)


def _evaluate_gizmo_pair_fluxes(
    flux_mode: GizmoFluxMode,
    physics_mode: GizmoPhysicsMode,
    gamma: float,
    cleaning_speed: float,
    damping_rate: float,
    dim: int,
    q_l: Array,
    q_r: Array,
    v_face: Array,
    face_normal: Array,
    has_area: Array,
    /,
) -> tuple[Array, Array, Array, Array | None, Array | None, Array, Array]:
    """Dispatch pair Riemann flux evaluation for Euler, ideal MHD, or GLM-MHD."""
    match physics_mode:
        case "euler":
            f_mass, f_mom, f_energy, w_n, max_speed = _euler_pair_flux(
                flux_mode,
                gamma,
                dim,
                q_l,
                q_r,
                v_face,
                face_normal,
                has_area,
            )
            return f_mass, f_mom, f_energy, None, None, w_n, max_speed
        case "ideal-mhd" | "glm-mhd":
            return _mhd_pair_flux(
                flux_mode,
                physics_mode,
                gamma,
                cleaning_speed,
                damping_rate,
                dim,
                q_l,
                q_r,
                v_face,
                face_normal,
                has_area,
            )
        case unknown:
            assert_never(unknown)


def _scatter_gizmo_rates(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    execution: ParticleExecutionPolicy,
    face_geom: GizmoFaceGeometryState,
    gamma: float,
    damping_rate: float,
    rho: Array,
    vel: Array,
    pres: Array,
    magnetic_field: ArrayLike | None,
    glm_scalar: ArrayLike | None,
    area: Array,
    has_area: Array,
    fluxes: tuple[Array, Array, Array, Array | None, Array | None, Array, Array],
    /,
) -> GizmoEvaluationResult:
    """Scatter conservative pair fluxes and assemble derived thermodynamic rates."""
    f_mass, f_mom, f_energy, f_mag, f_glm, w_n, max_speed = fluxes
    dtype = rho.dtype
    active = particles.active_mask
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    dm_dt = jnp.where(
        active,
        scatter_pair_exchange(
            pairs,
            -area * f_mass,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=has_area,
        ),
        zero,
    )
    dp_dt = jnp.where(
        active[:, None],
        scatter_pair_exchange(
            pairs,
            -area[:, None] * f_mom,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=has_area,
        ),
        zero,
    )
    de_dt = jnp.where(
        active,
        scatter_pair_exchange(
            pairs,
            -area * f_energy,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=has_area,
        ),
        zero,
    )
    dv_dt = jnp.where(
        active,
        scatter_pair_exchange(
            pairs,
            area * w_n,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=has_area,
        ),
        zero,
    )

    mag_rate: Array | None = None
    net_mag: Array | None = None
    mag_energy_rate = jnp.zeros((particles.capacity,), dtype=dtype)
    if f_mag is not None:
        mag_rate = jnp.where(
            active[:, None],
            scatter_pair_exchange(
                pairs,
                -area[:, None] * f_mag,
                size=particles.capacity,
                accumulation=execution.accumulation,
                valid=has_area,
            ),
            zero,
        )
        net_mag = compensated_sum(mag_rate, axis=0)
        if magnetic_field is not None:
            b_arr = jnp.asarray(magnetic_field, dtype=dtype)
            # d(0.5 * V * |B|^2)/dt = B . d(V B)/dt - 0.5 * |B|^2 * dV/dt.
            mag_energy_rate = (
                jnp.sum(b_arr * mag_rate, axis=-1)
                - half * jnp.sum(b_arr * b_arr, axis=-1) * dv_dt
            )

    glm_rate: Array | None = None
    if f_glm is not None and glm_scalar is not None:
        glm_flux_div = scatter_pair_exchange(
            pairs,
            -area * f_glm,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=has_area,
        )
        psi_arr = jnp.asarray(glm_scalar, dtype=dtype)
        # Include Tricco-Price -0.5 * V * psi_tilde * div(v) = -0.5 * dV/dt * psi_tilde.
        glm_rate = jnp.where(
            active,
            glm_flux_div
            - jnp.asarray(damping_rate, dtype=dtype) * face_geom.volume * psi_arr
            - half * dv_dt * psi_arr,
            zero,
        )

    masses = particles.safe_masses.astype(dtype)
    accel = jnp.where(
        active[:, None],
        (dp_dt - vel * dm_dt[:, None]) / masses[:, None],
        zero,
    )
    gm1 = jnp.asarray(gamma - 1.0, dtype=dtype)
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    u_spec = pres / (gm1 * safe_rho)
    v_sq = jnp.sum(vel * vel, axis=-1)
    thermal_num = (
        de_dt
        - jnp.sum(vel * dp_dt, axis=-1)
        + (half * v_sq - u_spec) * dm_dt
        - mag_energy_rate
    )
    du_dt = jnp.where(active, thermal_num / masses, zero)

    ok = (
        jnp.all(face_geom.successful)
        & jnp.all(jnp.isfinite(dm_dt))
        & jnp.all(jnp.isfinite(dp_dt))
        & jnp.all(jnp.isfinite(de_dt))
        & jnp.all(jnp.isfinite(du_dt))
    )
    if mag_rate is not None:
        ok = ok & jnp.all(jnp.isfinite(mag_rate))
    if glm_rate is not None:
        ok = ok & jnp.all(jnp.isfinite(glm_rate))

    return GizmoEvaluationResult(
        mass_rate=dm_dt,
        momentum_rate=dp_dt,
        total_energy_rate=de_dt,
        magnetic_flux_rate=mag_rate,
        glm_rate=glm_rate,
        acceleration=accel,
        internal_energy_rate=du_dt,
        max_signal_speed=jnp.max(jnp.where(has_area, max_speed, zero)),
        face_geometry=face_geom,
        net_mass_rate=compensated_sum(dm_dt, axis=0),
        net_momentum_rate=compensated_sum(dp_dt, axis=0),
        net_energy_rate=compensated_sum(de_dt, axis=0),
        net_magnetic_flux_rate=net_mag,
        successful=ok,
    )


def _evaluate_gizmo_core(
    flux_mode: GizmoFluxMode,
    physics_mode: GizmoPhysicsMode,
    gamma: float,
    quality_target: float,
    use_dual_limiter: bool,
    psi_1: float,
    psi_2: float,
    cleaning_speed: float,
    damping_rate: float,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    pressure: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    magnetic_field: ArrayLike | None,
    glm_scalar: ArrayLike | None,
    /,
) -> GizmoEvaluationResult:
    """Shared conservative GIZMO MFM/MFV kernel."""
    rho = jnp.asarray(density)
    dtype = rho.dtype
    vel = jnp.asarray(velocity, dtype=dtype)
    pres = jnp.asarray(pressure, dtype=dtype)
    dim = particles.ambient_dimension
    if rho.shape != (particles.capacity,) or pres.shape != (particles.capacity,):
        raise ValueError("density and pressure must have shape (particles,).")
    if vel.shape != (particles.capacity, dim):
        raise ValueError("velocity must have shape (particles, dimension).")

    h = _resolve_h(smoothing_length, particles.capacity, dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    valid = _active_pairs(particles, pairs, geometry, kernel, h)

    face_geom = gizmo_face_geometry(
        particles,
        pairs,
        geometry,
        kernel,
        h,
        execution,
        quality_target=quality_target,
    )
    prim = _assemble_primitive_matrix(
        physics_mode,
        particles.capacity,
        dim,
        rho,
        vel,
        pres,
        magnetic_field,
        glm_scalar,
    )
    q_l, q_r, _ = gizmo_limited_face_states(
        particles,
        prim,
        h,
        pairs,
        geometry,
        face_geom,
        kernel,
        execution,
        use_dual_limiter=use_dual_limiter,
        psi_1=psi_1,
        psi_2=psi_2,
    )

    h_sum = jnp.maximum(h[left] + h[right], jnp.finfo(dtype).tiny)
    frac_l = h[left] / h_sum
    v_face = vel[left] + frac_l[:, None] * (vel[right] - vel[left])
    has_area = valid & (face_geom.face_area_magnitude > zero)
    area = jnp.where(has_area, face_geom.face_area_magnitude, zero)

    fluxes = _evaluate_gizmo_pair_fluxes(
        flux_mode,
        physics_mode,
        gamma,
        cleaning_speed,
        damping_rate,
        dim,
        q_l,
        q_r,
        v_face,
        face_geom.face_normal,
        has_area,
    )
    return _scatter_gizmo_rates(
        particles,
        pairs,
        execution,
        face_geom,
        gamma,
        damping_rate,
        rho,
        vel,
        pres,
        magnetic_field,
        glm_scalar,
        area,
        has_area,
        fluxes,
    )


def evaluate_gizmo_mfm(
    plan: GizmoMFMPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    pressure: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    magnetic_field: ArrayLike | None = None,
    glm_scalar: ArrayLike | None = None,
) -> GizmoEvaluationResult:
    """Evaluate Hopkins (2015) Meshless Finite-Mass (exact zero mass flux)."""
    if not isinstance(plan, GizmoMFMPlan):
        raise TypeError("plan must be a GizmoMFMPlan.")
    return _evaluate_gizmo_core(
        "mfm",
        plan.physics_mode,
        plan.gamma,
        plan.quality_target,
        plan.use_dual_limiter,
        plan.psi_1,
        plan.psi_2,
        plan.cleaning_speed,
        plan.damping_rate,
        particles,
        density,
        velocity,
        pressure,
        smoothing_length,
        pairs,
        geometry,
        kernel,
        execution,
        magnetic_field,
        glm_scalar,
    )


def evaluate_gizmo_mfv(
    plan: GizmoMFVPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    velocity: ArrayLike,
    pressure: ArrayLike,
    smoothing_length: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    magnetic_field: ArrayLike | None = None,
    glm_scalar: ArrayLike | None = None,
) -> GizmoEvaluationResult:
    """Evaluate Hopkins (2015) Meshless Finite-Volume (ALE moving-face flux)."""
    if not isinstance(plan, GizmoMFVPlan):
        raise TypeError("plan must be a GizmoMFVPlan.")
    return _evaluate_gizmo_core(
        "mfv",
        plan.physics_mode,
        plan.gamma,
        plan.quality_target,
        plan.use_dual_limiter,
        plan.psi_1,
        plan.psi_2,
        plan.cleaning_speed,
        plan.damping_rate,
        particles,
        density,
        velocity,
        pressure,
        smoothing_length,
        pairs,
        geometry,
        kernel,
        execution,
        magnetic_field,
        glm_scalar,
    )


__all__ = [
    "GizmoEvaluationResult",
    "GizmoFaceGeometryState",
    "GizmoFluxMode",
    "GizmoMFMPlan",
    "GizmoMFVPlan",
    "GizmoPhysicsMode",
    "evaluate_gizmo_mfm",
    "evaluate_gizmo_mfv",
    "gizmo_face_geometry",
    "gizmo_limited_face_states",
]
