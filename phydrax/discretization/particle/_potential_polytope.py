#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Smooth Houlsby-Boon potential particles and sharp-edged convex rock blocks."""

from __future__ import annotations

from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._custom_root import custom_root
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...nonlinear import LocalRootPlan
from ._rigid_body import quaternion_rotation_matrix


_SMALL_SOLVE_3 = SmallLinearSolvePlan(3)
_SMALL_SOLVE_4 = SmallLinearSolvePlan(4)
_RAY_ROOT_PLAN = LocalRootPlan(
    maximum_steps=24,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="potential-polytope-surface-ray",
)


def _safe_sqrt(value: Array, /) -> Array:
    """Reverse-mode AD-safe square root returning zero at nonpositive inputs."""
    pos = value > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, value, 1.0)), 0.0)


def _safe_norm(vec: Array, /, *, axis: int = -1, keepdims: bool = False) -> Array:
    """Reverse-mode AD-safe Euclidean norm with finite zero-vector gradients."""
    sq = jnp.sum(vec * vec, axis=axis, keepdims=keepdims)
    pos = sq > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def _validate_plane_arrays(
    plane_normals: ArrayLike,
    plane_offsets: ArrayLike,
    plane_mask: ArrayLike | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normals = np.asarray(plane_normals, dtype=np.float64)
    offsets = np.asarray(plane_offsets, dtype=np.float64)
    if normals.ndim != 3 or normals.shape[2] != 3 or normals.shape[0] == 0:
        raise ValueError("plane_normals must have nonempty shape (bodies, planes, 3).")
    body_count, plane_count, _ = normals.shape
    if plane_count < 4:
        raise ValueError("Closed 3-D convex polytopes require at least 4 planes.")
    if offsets.shape != (body_count, plane_count):
        raise ValueError("plane_offsets must have shape (bodies, planes).")
    mask = (
        np.ones((body_count, plane_count), dtype=np.bool_)
        if plane_mask is None
        else np.asarray(plane_mask, dtype=np.bool_)
    )
    if mask.shape != (body_count, plane_count):
        raise ValueError("plane_mask must have shape (bodies, planes).")
    if np.any(np.sum(mask, axis=-1) < 4):
        raise ValueError("Each polytope must have at least 4 active bounding planes.")
    if np.any(~np.isfinite(normals)) or np.any(~np.isfinite(offsets)):
        raise ValueError("Polytope plane normals and offsets must be finite.")
    norms = np.linalg.norm(normals, axis=-1)
    if np.any(mask & (norms <= 0.0)) or np.any(mask & (offsets <= 0.0)):
        raise ValueError(
            "Active polytope planes require nonzero normals and strictly positive offsets."
        )
    safe_norms = np.where(mask, norms, 1.0)
    unit_normals = np.where(mask[..., None], normals / safe_norms[..., None], 0.0)
    clean_offsets = np.where(mask, offsets, 1.0)
    return unit_normals, clean_offsets, mask


def _broadcast_body_scalar(value: ArrayLike, body_count: int, name: str, /) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full((body_count,), float(array), dtype=np.float64)
    if array.shape != (body_count,) or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be finite with shape ({body_count},).")
    return array


def _broadcast_face_property(
    value: ArrayLike,
    shape: tuple[int, int],
    name: str,
    /,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(shape, float(array), dtype=np.float64)
    elif array.shape == (shape[0],):
        array = np.broadcast_to(array[:, None], shape).copy()
    if array.shape != shape or np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must be finite with shape {shape}.")
    return array


def _custom_small_linear_solve(
    plan: SmallLinearSolvePlan,
    linearize: Callable[[Array], Array],
    right_hand_side: Array,
    /,
) -> Array:
    """Solve linear tangent system J dz = rhs and its transpose via phydrax.linalg."""
    basis = jnp.eye(plan.dimension, dtype=right_hand_side.dtype)
    matrix = jax.vmap(linearize)(basis).T

    def solve_branch(operator: Array, right: Array) -> Array:
        row_scale = jnp.maximum(_safe_norm(operator, axis=-1), 1.0e-30)
        row_scaled = operator / row_scale[:, None]
        col_scale = jnp.maximum(_safe_norm(row_scaled, axis=0), 1.0e-30)
        equilibrated = row_scaled / col_scale[None, :]
        solved = solve_small_linear(plan, equilibrated, right / row_scale)
        return jnp.where(
            jnp.all(solved.successful),
            solved.value / col_scale,
            jnp.full_like(solved.value, jnp.nan),
        )

    return jax.lax.custom_linear_solve(
        linearize,
        right_hand_side,
        solve=lambda _, right: solve_branch(matrix, right),
        transpose_solve=lambda _, right: solve_branch(matrix.T, right),
    )


def _potential_particle_local_value(
    local_point: Array,
    normals: Array,
    offsets: Array,
    mask: Array,
    rounding_radius: Array,
    sphericality: Array,
    sphere_radius: Array,
    /,
) -> Array:
    """Evaluate Houlsby-Boon smooth C1 strictly convex potential in local coordinates."""
    signed = contract("mi,i->m", normals, local_point) - offsets
    excess = jnp.where(mask, jnp.maximum(signed, 0.0), 0.0)
    polytope_term = jnp.sum(excess * excess) / (rounding_radius * rounding_radius) - 1.0
    sphere_term = (
        jnp.sum(local_point * local_point) / (sphere_radius * sphere_radius) - 1.0
    )
    return (1.0 - sphericality) * polytope_term + sphericality * sphere_term


def _potential_particle_world_eval(
    world_point: Array,
    center: Array,
    rotation: Array,
    normals: Array,
    offsets: Array,
    mask: Array,
    rounding_radius: Array,
    sphericality: Array,
    sphere_radius: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Evaluate world-space potential, gradient, and generalized SPD Hessian."""
    world_normals = contract("ij,mj->mi", rotation, normals)
    delta = world_point - center
    signed = contract("mi,i->m", world_normals, delta) - offsets
    active = mask & (signed > 0.0)
    excess = jnp.where(active, signed, 0.0)
    inv_r2 = (1.0 - sphericality) / (rounding_radius * rounding_radius)
    inv_R2 = sphericality / (sphere_radius * sphere_radius)

    value = (1.0 - sphericality) * (
        jnp.sum(excess * excess) / (rounding_radius * rounding_radius) - 1.0
    ) + sphericality * (jnp.sum(delta * delta) / (sphere_radius * sphere_radius) - 1.0)
    gradient = (
        2.0 * inv_r2 * contract("m,mi->i", excess, world_normals) + 2.0 * inv_R2 * delta
    )
    active_weight = jnp.where(active, 2.0 * inv_r2, 0.0)
    hessian = contract(
        "m,mi,mj->ij", active_weight, world_normals, world_normals
    ) + 2.0 * inv_R2 * jnp.eye(3, dtype=world_point.dtype)
    return value, gradient, hessian


@final
class PotentialParticleShapePlan(StrictModule, NonTrainableState):
    """Houlsby-Boon C1 strictly convex smooth polytopes defined by M half-spaces.

    Each body is represented in local coordinates by the strictly convex
    ``C^1`` level surface ``f(x) = 0`` with

    ``f(x) = (1 - k) * (sum_m max(a_m . x - d_m, 0)^2 / r^2 - 1)
             + k * (||x||^2 / R^2 - 1)``

    where ``a_m`` are outward unit plane normals, ``d_m > 0`` are plane
    distances, ``r > 0`` is the rounding radius, ``k in (0, 1)`` is the
    sphericality weight, and ``R > 0`` is the shadow-sphere radius.
    """

    plane_normals: Array
    plane_offsets: Array
    plane_mask: Array
    rounding_radius: Array
    sphericality: Array
    sphere_radius: Array
    newton_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        plane_normals: ArrayLike,
        plane_offsets: ArrayLike,
        /,
        rounding_radius: ArrayLike,
        sphericality: ArrayLike,
        *,
        sphere_radius: ArrayLike | None = None,
        plane_mask: ArrayLike | None = None,
        newton_iterations: int = 32,
        tolerance: float = 1.0e-11,
        plan_id: str | None = None,
    ) -> None:
        unit_normals, offsets, mask = _validate_plane_arrays(
            plane_normals, plane_offsets, plane_mask
        )
        body_count = unit_normals.shape[0]
        rounding = _broadcast_body_scalar(rounding_radius, body_count, "rounding_radius")
        sphere_weight = _broadcast_body_scalar(sphericality, body_count, "sphericality")
        if np.any(rounding <= 0.0):
            raise ValueError("rounding_radius must be strictly positive.")
        if np.any((sphere_weight <= 0.0) | (sphere_weight >= 1.0)):
            raise ValueError("sphericality k must satisfy 0 < k < 1.")
        if sphere_radius is None:
            max_offset = np.max(np.where(mask, offsets, 0.0), axis=-1)
            shadow_radius = max_offset + rounding
        else:
            shadow_radius = _broadcast_body_scalar(
                sphere_radius, body_count, "sphere_radius"
            )
        if np.any(shadow_radius <= 0.0):
            raise ValueError("sphere_radius must be strictly positive.")
        if (
            isinstance(newton_iterations, bool)
            or not isinstance(newton_iterations, int)
            or newton_iterations <= 0
        ):
            raise ValueError("newton_iterations must be a positive integer.")
        tol = float(tolerance)
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("tolerance must be finite and strictly positive.")

        generated = canonical_fingerprint(
            {
                "kind": "potential-particle-shape-plan",
                "values": array_tree_fingerprint(
                    {
                        "plane_normals": unit_normals,
                        "plane_offsets": offsets,
                        "plane_mask": mask,
                        "rounding_radius": rounding,
                        "sphericality": sphere_weight,
                        "sphere_radius": shadow_radius,
                    }
                ),
                "newton_iterations": newton_iterations,
                "tolerance": tol,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.plane_normals = jnp.asarray(unit_normals, dtype=jnp.float64)
        self.plane_offsets = jnp.asarray(offsets, dtype=jnp.float64)
        self.plane_mask = jnp.asarray(mask, dtype=jnp.bool_)
        self.rounding_radius = jnp.asarray(rounding, dtype=jnp.float64)
        self.sphericality = jnp.asarray(sphere_weight, dtype=jnp.float64)
        self.sphere_radius = jnp.asarray(shadow_radius, dtype=jnp.float64)
        self.newton_iterations = newton_iterations
        self.tolerance = tol
        self.plan_id = identifier

    @property
    def body_count(self) -> int:
        return self.plane_normals.shape[0]

    @property
    def plane_capacity(self) -> int:
        return self.plane_normals.shape[1]

    def local_potential(
        self, local_points: ArrayLike, body_indices: ArrayLike, /
    ) -> Array:
        """Evaluate ``f(x_local)`` for batched query points and body indices."""
        points = jnp.asarray(local_points, dtype=self.plane_normals.dtype)
        indices = jnp.asarray(body_indices, dtype=jnp.int32)
        if points.ndim == 1:
            if points.shape != (3,) or indices.shape != ():
                raise ValueError(
                    "Single-point query requires shape (3,) and scalar index."
                )
            return _potential_particle_local_value(
                points,
                self.plane_normals[indices],
                self.plane_offsets[indices],
                self.plane_mask[indices],
                self.rounding_radius[indices],
                self.sphericality[indices],
                self.sphere_radius[indices],
            )
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or indices.shape != (points.shape[0],)
        ):
            raise ValueError(
                "Batched query requires points (P, 3) and body_indices (P,)."
            )
        return jax.vmap(_potential_particle_local_value)(
            points,
            self.plane_normals[indices],
            self.plane_offsets[indices],
            self.plane_mask[indices],
            self.rounding_radius[indices],
            self.sphericality[indices],
            self.sphere_radius[indices],
        )

    def resolve_contacts(
        self,
        positions: ArrayLike,
        orientations: ArrayLike,
        left_indices: ArrayLike,
        right_indices: ArrayLike,
        /,
    ) -> PotentialParticleContactResult:
        """Resolve batched pairwise contacts with exact KKT implicit-function AD."""
        return resolve_potential_particle_contacts(
            self, positions, orientations, left_indices, right_indices
        )


@final
class PotentialParticleContactResult(StrictModule):
    contact_point: Array
    normal: Array
    overlap: Array
    gap: Array
    potential_value: Array
    residual: Array
    converged: Array
    plan_id: str = eqx.field(static=True)


def _potential_particle_dual_newton(
    eval_left: Callable[[Array], tuple[Array, Array, Array]],
    eval_right: Callable[[Array], tuple[Array, Array, Array]],
    kkt_residual: Callable[[Array], Array],
    guess: Array,
    /,
    *,
    newton_iterations: int,
    tolerance: float,
) -> Array:
    """Globally convergent convex dual-Newton + 4x4 KKT polish for potential particles."""
    dtype = guess.dtype

    def minimize_weighted_sum(theta: Array, x_start: Array, inner_steps: int) -> Array:
        def weighted_val(x: Array) -> Array:
            fa, _, _ = eval_left(x)
            fb, _, _ = eval_right(x)
            return (1.0 - theta) * fa + theta * fb

        def inner_body(_idx: int, x: Array) -> Array:
            fa, ga, ha = eval_left(x)
            fb, gb, hb = eval_right(x)
            f0 = (1.0 - theta) * fa + theta * fb
            grad = (1.0 - theta) * ga + theta * gb
            hess = (1.0 - theta) * ha + theta * hb
            solved = solve_small_linear(_SMALL_SOLVE_3, hess, -grad)
            step = jnp.where(
                jnp.all(solved.successful) & jnp.all(jnp.isfinite(solved.value)),
                solved.value,
                jnp.zeros_like(x),
            )
            slope = jnp.dot(grad, step)

            def ls_body(
                _ls: int, carry: tuple[Array, Array, Array]
            ) -> tuple[Array, Array, Array]:
                alpha, best_x, done = carry
                trial = x + alpha * step
                ft = weighted_val(trial)
                ok = ~done & jnp.isfinite(ft) & (ft <= f0 + 1.0e-4 * alpha * slope)
                return 0.5 * alpha, jnp.where(ok, trial, best_x), done | ok

            _, x_next, accepted = jax.lax.fori_loop(
                0,
                14,
                ls_body,
                (
                    jnp.asarray(1.0, dtype=dtype),
                    x,
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
            )
            done_inner = _safe_norm(grad) <= tolerance * 0.1
            return jnp.where(done_inner | ~accepted, x, x_next)

        return jax.lax.fori_loop(0, inner_steps, inner_body, x_start)

    x_init = guess[:3]
    theta_init = jnp.clip(guess[3], 1.0e-6, 1.0 - 1.0e-6)
    outer_steps = max(newton_iterations, 24)
    inner_steps = 10

    def outer_body(
        _out: int, carry: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array]:
        x_curr, theta, lo, hi = carry
        x_opt = minimize_weighted_sum(theta, x_curr, inner_steps)
        fa, ga, ha = eval_left(x_opt)
        fb, gb, hb = eval_right(x_opt)
        h_val = fa - fb
        new_lo = jnp.where(h_val < 0.0, theta, lo)
        new_hi = jnp.where(h_val >= 0.0, theta, hi)

        diff_g = ga - gb
        hess = (1.0 - theta) * ha + theta * hb
        solved = solve_small_linear(_SMALL_SOLVE_3, hess, diff_g)
        dh = jnp.where(
            jnp.all(solved.successful) & jnp.all(jnp.isfinite(solved.value)),
            jnp.dot(diff_g, solved.value),
            jnp.asarray(0.0, dtype=dtype),
        )
        newton_theta = theta - h_val / jnp.where(dh > 1.0e-18, dh, 1.0)
        use_newton = (
            (dh > 1.0e-18)
            & jnp.isfinite(newton_theta)
            & (newton_theta > new_lo)
            & (newton_theta < new_hi)
        )
        midpoint = 0.5 * (new_lo + new_hi)
        next_theta = jnp.where(use_newton, newton_theta, midpoint)
        converged = (jnp.abs(h_val) <= tolerance * 0.1) & (
            _safe_norm((1.0 - theta) * ga + theta * gb) <= tolerance * 0.1
        )
        return x_opt, jnp.where(converged, theta, next_theta), new_lo, new_hi

    x_final, theta_final, _, _ = jax.lax.fori_loop(
        0,
        outer_steps,
        outer_body,
        (
            x_init,
            theta_init,
            jnp.asarray(1.0e-12, dtype=dtype),
            jnp.asarray(1.0 - 1.0e-12, dtype=dtype),
        ),
    )
    x_final = minimize_weighted_sum(theta_final, x_final, inner_steps)
    state = jnp.concatenate((x_final, jnp.asarray([theta_final], dtype=dtype)))

    def polish_step(_pol: int, curr: Array) -> Array:
        pt = curr[:3]
        th = curr[3]
        fa, ga, ha = eval_left(pt)
        fb, gb, hb = eval_right(pt)
        res = jnp.concatenate(
            ((1.0 - th) * ga + th * gb, jnp.asarray([fa - fb], dtype=dtype))
        )
        top = jnp.concatenate(((1.0 - th) * ha + th * hb, (gb - ga)[:, None]), axis=1)
        bot = jnp.concatenate((ga - gb, jnp.zeros((1,), dtype=dtype)), axis=0)[None, :]
        jac = jnp.concatenate((top, bot), axis=0)
        solved = solve_small_linear(_SMALL_SOLVE_4, jac, res)
        cand = curr - solved.value
        cand_res = kkt_residual(cand)
        improve = (
            jnp.all(solved.successful)
            & jnp.all(jnp.isfinite(cand))
            & (cand[3] > 0.0)
            & (cand[3] < 1.0)
            & (_safe_norm(cand_res) < _safe_norm(res))
        )
        return jnp.where(improve, cand, curr)

    return jax.lax.fori_loop(0, 4, polish_step, state)


def _solve_potential_particle_kkt_pair(
    left_center: Array,
    left_rotation: Array,
    left_normals: Array,
    left_offsets: Array,
    left_mask: Array,
    left_r: Array,
    left_k: Array,
    left_R: Array,
    right_center: Array,
    right_rotation: Array,
    right_normals: Array,
    right_offsets: Array,
    right_mask: Array,
    right_r: Array,
    right_k: Array,
    right_R: Array,
    /,
    *,
    newton_iterations: int,
    tolerance: float,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    dtype = left_center.dtype

    def eval_left(x: Array) -> tuple[Array, Array, Array]:
        return _potential_particle_world_eval(
            x,
            left_center,
            left_rotation,
            left_normals,
            left_offsets,
            left_mask,
            left_r,
            left_k,
            left_R,
        )

    def eval_right(x: Array) -> tuple[Array, Array, Array]:
        return _potential_particle_world_eval(
            x,
            right_center,
            right_rotation,
            right_normals,
            right_offsets,
            right_mask,
            right_r,
            right_k,
            right_R,
        )

    def kkt_residual(state: Array) -> Array:
        point = state[:3]
        theta = state[3]
        f_a, g_a, _ = eval_left(point)
        f_b, g_b, _ = eval_right(point)
        return jnp.concatenate(
            ((1.0 - theta) * g_a + theta * g_b, jnp.asarray([f_a - f_b], dtype=dtype))
        )

    def dual_newton_solve(residual_fn: Callable[[Array], Array], guess: Array) -> Array:
        del residual_fn
        return _potential_particle_dual_newton(
            eval_left,
            eval_right,
            kkt_residual,
            guess,
            newton_iterations=newton_iterations,
            tolerance=tolerance,
        )

    def tangent_solve(linearize: Callable[[Array], Array], rhs: Array) -> Array:
        return _custom_small_linear_solve(_SMALL_SOLVE_4, linearize, rhs)

    x0 = (right_R * left_center + left_R * right_center) / jnp.maximum(
        left_R + right_R, 1.0e-12
    )
    _, g_a0, _ = eval_left(x0)
    _, g_b0, _ = eval_right(x0)
    na0 = _safe_norm(g_a0)
    nb0 = _safe_norm(g_b0)
    theta0 = jnp.clip(na0 / jnp.maximum(na0 + nb0, 1.0e-12), 1.0e-3, 1.0 - 1.0e-3)
    initial_state = jnp.concatenate((x0, jnp.asarray([theta0], dtype=dtype)))

    root_state = custom_root(
        kkt_residual, initial_state, dual_newton_solve, tangent_solve
    )
    contact_point = root_state[:3]
    final_res = kkt_residual(root_state)
    residual_norm = _safe_norm(final_res)

    f_a, g_a, _ = eval_left(contact_point)
    f_b, g_b, _ = eval_right(contact_point)
    potential_value = 0.5 * (f_a + f_b)

    # Normal points from right (B) to left (A), matching Phydrax contact convention.
    raw_normal = g_b - g_a
    raw_norm = _safe_norm(raw_normal)
    fallback_dir = left_center - right_center
    fallback_norm = _safe_norm(fallback_dir)
    fallback_unit = jnp.where(
        fallback_norm > 1.0e-30,
        fallback_dir / jnp.where(fallback_norm > 1.0e-30, fallback_norm, 1.0),
        jnp.asarray([1.0, 0.0, 0.0], dtype=dtype),
    )
    normal = jnp.where(
        raw_norm > 1.0e-14,
        raw_normal / jnp.where(raw_norm > 1.0e-14, raw_norm, 1.0),
        fallback_unit,
    )

    overlapping = potential_value < 0.0
    # Overlap branch: exact surface intersections along the common normal through x*.
    t_a_init = jnp.maximum(-f_a / jnp.maximum(_safe_norm(g_a), 1.0e-12), 1.0e-6)
    t_b_init = jnp.maximum(-f_b / jnp.maximum(_safe_norm(g_b), 1.0e-12), 1.0e-6)
    t_a = _RAY_ROOT_PLAN.solve(
        lambda t: eval_left(contact_point - t * normal)[0],
        jnp.where(overlapping, t_a_init, 1.0e-4),
    )
    t_b = _RAY_ROOT_PLAN.solve(
        lambda t: eval_right(contact_point + t * normal)[0],
        jnp.where(overlapping, t_b_init, 1.0e-4),
    )
    overlap_depth = jnp.maximum(t_a + t_b, 0.0)

    # Separated branch: exact radial ray surface intersections from centers to x*.
    vec_a = contact_point - left_center
    vec_b = contact_point - right_center
    safe_vec_a = jnp.where(
        _safe_norm(vec_a) > 1.0e-12,
        vec_a,
        -left_R * normal,
    )
    safe_vec_b = jnp.where(
        _safe_norm(vec_b) > 1.0e-12,
        vec_b,
        right_R * normal,
    )
    alpha_init = 1.0 / jnp.sqrt(jnp.maximum(1.0 + potential_value, 1.0))
    alpha_a = _RAY_ROOT_PLAN.solve(
        lambda a: eval_left(left_center + a * safe_vec_a)[0],
        jnp.where(overlapping, 1.0, alpha_init),
    )
    alpha_b = _RAY_ROOT_PLAN.solve(
        lambda a: eval_right(right_center + a * safe_vec_b)[0],
        jnp.where(overlapping, 1.0, alpha_init),
    )
    surface_a = left_center + alpha_a * safe_vec_a
    surface_b = right_center + alpha_b * safe_vec_b
    separated_gap = jnp.maximum(jnp.dot(surface_b - surface_a, -normal), 0.0)

    gap = jnp.where(overlapping, -overlap_depth, separated_gap)
    overlap = jnp.where(overlapping, overlap_depth, 0.0)
    converged = (
        jnp.isfinite(residual_norm)
        & (residual_norm <= max(tolerance * 100.0, 1.0e-8))
        & jnp.all(jnp.isfinite(contact_point))
        & jnp.all(jnp.isfinite(normal))
        & jnp.isfinite(gap)
    )
    return contact_point, normal, overlap, gap, potential_value, residual_norm, converged


def resolve_potential_particle_contacts(
    plan: PotentialParticleShapePlan,
    positions: ArrayLike,
    orientations: ArrayLike,
    left_indices: ArrayLike,
    right_indices: ArrayLike,
    /,
) -> PotentialParticleContactResult:
    """Resolve batched pairwise contacts for Houlsby-Boon potential particles."""
    if not isinstance(plan, PotentialParticleShapePlan):
        raise TypeError("plan must be a PotentialParticleShapePlan.")
    pos = jnp.asarray(positions, dtype=plan.plane_normals.dtype)
    ori = jnp.asarray(orientations, dtype=plan.plane_normals.dtype)
    left = jnp.asarray(left_indices, dtype=jnp.int32)
    right = jnp.asarray(right_indices, dtype=jnp.int32)
    if pos.shape != (plan.body_count, 3) or ori.shape != (plan.body_count, 4):
        raise ValueError("positions/orientations do not match plan body capacity.")
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("left_indices and right_indices must be matching rank-1 arrays.")

    rotations = quaternion_rotation_matrix(ori)

    def resolve_one(
        lc: Array,
        lr: Array,
        ln: Array,
        lo: Array,
        lm: Array,
        lrad: Array,
        lk: Array,
        lR: Array,
        rc: Array,
        rr: Array,
        rn: Array,
        ro: Array,
        rm: Array,
        rrad: Array,
        rk: Array,
        rR: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        return _solve_potential_particle_kkt_pair(
            lc,
            lr,
            ln,
            lo,
            lm,
            lrad,
            lk,
            lR,
            rc,
            rr,
            rn,
            ro,
            rm,
            rrad,
            rk,
            rR,
            newton_iterations=plan.newton_iterations,
            tolerance=plan.tolerance,
        )

    point, normal, overlap, gap, potential, residual, converged = jax.vmap(resolve_one)(
        pos[left],
        rotations[left],
        plan.plane_normals[left],
        plan.plane_offsets[left],
        plan.plane_mask[left],
        plan.rounding_radius[left],
        plan.sphericality[left],
        plan.sphere_radius[left],
        pos[right],
        rotations[right],
        plan.plane_normals[right],
        plan.plane_offsets[right],
        plan.plane_mask[right],
        plan.rounding_radius[right],
        plan.sphericality[right],
        plan.sphere_radius[right],
    )
    return PotentialParticleContactResult(
        point, normal, overlap, gap, potential, residual, converged, plan.plan_id
    )


@final
class PotentialBlockShapePlan(StrictModule, NonTrainableState):
    """Sharp-edged convex polyhedral rock blocks with per-face joint properties.

    Each block is defined by ``M`` half-space inequalities ``a_m . x <= b_m``
    together with rock-joint face properties ``(cohesion, friction,
    normal_stiffness, shear_stiffness)``. Contact resolution locates the
    strictly interior overlap point via the 3x3 SPD analytic center
    ``min -sum_m log(b_m - a_m . x)``, selects active interacting faces and
    their face-specific joint parameters, and computes differentiable contact
    geometry and normal response.
    """

    plane_normals: Array
    plane_offsets: Array
    plane_mask: Array
    face_cohesion: Array
    face_friction: Array
    face_normal_stiffness: Array
    face_shear_stiffness: Array
    newton_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        plane_normals: ArrayLike,
        plane_offsets: ArrayLike,
        /,
        *,
        face_cohesion: ArrayLike = 0.0,
        face_friction: ArrayLike = 0.5,
        face_normal_stiffness: ArrayLike = 1.0e6,
        face_shear_stiffness: ArrayLike = 5.0e5,
        plane_mask: ArrayLike | None = None,
        newton_iterations: int = 32,
        tolerance: float = 1.0e-11,
        plan_id: str | None = None,
    ) -> None:
        unit_normals, offsets, mask = _validate_plane_arrays(
            plane_normals, plane_offsets, plane_mask
        )
        shape = (unit_normals.shape[0], unit_normals.shape[1])
        cohesion = _broadcast_face_property(face_cohesion, shape, "face_cohesion")
        friction = _broadcast_face_property(face_friction, shape, "face_friction")
        kn = _broadcast_face_property(
            face_normal_stiffness, shape, "face_normal_stiffness"
        )
        ks = _broadcast_face_property(face_shear_stiffness, shape, "face_shear_stiffness")
        if (
            np.any(mask & (cohesion < 0.0))
            or np.any(mask & (friction < 0.0))
            or np.any(mask & (kn <= 0.0))
            or np.any(mask & (ks < 0.0))
        ):
            raise ValueError(
                "Active face joint properties require cohesion>=0, friction>=0, "
                "normal_stiffness>0, and shear_stiffness>=0."
            )
        if (
            isinstance(newton_iterations, bool)
            or not isinstance(newton_iterations, int)
            or newton_iterations <= 0
        ):
            raise ValueError("newton_iterations must be a positive integer.")
        tol = float(tolerance)
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("tolerance must be finite and strictly positive.")

        cohesion_clean = np.where(mask, cohesion, 0.0)
        friction_clean = np.where(mask, friction, 0.0)
        kn_clean = np.where(mask, kn, 1.0)
        ks_clean = np.where(mask, ks, 0.0)
        generated = canonical_fingerprint(
            {
                "kind": "potential-block-shape-plan",
                "values": array_tree_fingerprint(
                    {
                        "plane_normals": unit_normals,
                        "plane_offsets": offsets,
                        "plane_mask": mask,
                        "face_cohesion": cohesion_clean,
                        "face_friction": friction_clean,
                        "face_normal_stiffness": kn_clean,
                        "face_shear_stiffness": ks_clean,
                    }
                ),
                "newton_iterations": newton_iterations,
                "tolerance": tol,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.plane_normals = jnp.asarray(unit_normals, dtype=jnp.float64)
        self.plane_offsets = jnp.asarray(offsets, dtype=jnp.float64)
        self.plane_mask = jnp.asarray(mask, dtype=jnp.bool_)
        self.face_cohesion = jnp.asarray(cohesion_clean, dtype=jnp.float64)
        self.face_friction = jnp.asarray(friction_clean, dtype=jnp.float64)
        self.face_normal_stiffness = jnp.asarray(kn_clean, dtype=jnp.float64)
        self.face_shear_stiffness = jnp.asarray(ks_clean, dtype=jnp.float64)
        self.newton_iterations = newton_iterations
        self.tolerance = tol
        self.plan_id = identifier

    @property
    def body_count(self) -> int:
        return self.plane_normals.shape[0]

    @property
    def plane_capacity(self) -> int:
        return self.plane_normals.shape[1]

    def resolve_contacts(
        self,
        positions: ArrayLike,
        orientations: ArrayLike,
        left_indices: ArrayLike,
        right_indices: ArrayLike,
        /,
    ) -> PotentialBlockContactResult:
        """Resolve batched rock-block contacts via 3x3 SPD analytic center."""
        return resolve_potential_block_contacts(
            self, positions, orientations, left_indices, right_indices
        )


@final
class PotentialBlockContactResult(StrictModule):
    contact_point: Array
    normal: Array
    overlap: Array
    gap: Array
    overlapping: Array
    left_active_face: Array
    right_active_face: Array
    cohesion: Array
    friction: Array
    normal_stiffness: Array
    shear_stiffness: Array
    normal_force: Array
    converged: Array
    plan_id: str = eqx.field(static=True)


def _phase1_chebyshev_seed(
    all_normals: Array,
    all_offsets: Array,
    all_mask: Array,
    x_mid: Array,
    char_scale: Array,
    /,
) -> tuple[Array, Array]:
    """Locate strictly interior overlap seed or separation certificate via 4x4 SPD barrier."""
    dtype = all_normals.dtype
    reg = jnp.asarray(1.0e-10, dtype=dtype) / jnp.maximum(
        char_scale * char_scale, 1.0e-12
    )
    initial_violation = jnp.max(
        jnp.where(
            all_mask, contract("mi,i->m", all_normals, x_mid) - all_offsets, -jnp.inf
        )
    )
    s_init = initial_violation + 0.25 * char_scale
    z_init = jnp.concatenate((x_mid, jnp.asarray([s_init], dtype=dtype)))
    barrier_schedule = jnp.asarray(
        [4.0, 25.0, 160.0, 1000.0, 8000.0, 64000.0, 5.0e5], dtype=dtype
    ) / jnp.maximum(char_scale, 1.0e-12)

    def objective(z: Array, t_param: Array) -> tuple[Array, Array]:
        x = z[:3]
        s = z[3]
        slacks = all_offsets + s - contract("mi,i->m", all_normals, x)
        feasible = jnp.all(~all_mask | (slacks > 0.0))
        safe_slacks = jnp.where(all_mask, jnp.maximum(slacks, 1.0e-30), 1.0)
        val = (
            t_param * s
            - jnp.sum(jnp.where(all_mask, jnp.log(safe_slacks), 0.0))
            + 0.5 * reg * (jnp.sum((x - x_mid) ** 2) + s * s)
        )
        return val, feasible

    def stage_body(stage_idx: int, z_curr: Array) -> Array:
        t_param = barrier_schedule[stage_idx]

        def newton_step(_step: int, z: Array) -> Array:
            x = z[:3]
            s = z[3]
            slacks = all_offsets + s - contract("mi,i->m", all_normals, x)
            inv_s = jnp.where(all_mask, 1.0 / jnp.maximum(slacks, 1.0e-30), 0.0)
            inv_s2 = inv_s * inv_s

            gx = contract("m,mi->i", inv_s, all_normals) + reg * (x - x_mid)
            gs = t_param - jnp.sum(inv_s) + reg * s
            grad = jnp.concatenate((gx, jnp.asarray([gs], dtype=dtype)))

            hxx = contract(
                "m,mi,mj->ij", inv_s2, all_normals, all_normals
            ) + reg * jnp.eye(3, dtype=dtype)
            hxs = -contract("m,mi->i", inv_s2, all_normals)
            hss = jnp.sum(inv_s2) + reg
            top = jnp.concatenate((hxx, hxs[:, None]), axis=1)
            bottom = jnp.concatenate((hxs, jnp.asarray([hss], dtype=dtype)), axis=0)[
                None, :
            ]
            hess = jnp.concatenate((top, bottom), axis=0)

            solved = solve_small_linear(_SMALL_SOLVE_4, hess, -grad)
            step = jnp.where(
                jnp.all(solved.successful) & jnp.all(jnp.isfinite(solved.value)),
                solved.value,
                jnp.zeros_like(z),
            )
            f0, _feas0 = objective(z, t_param)
            slope = jnp.dot(grad, step)

            def ls_body(
                _ls: int, carry: tuple[Array, Array, Array]
            ) -> tuple[Array, Array, Array]:
                alpha, best_z, done = carry
                trial = z + alpha * step
                ft, feas = objective(trial, t_param)
                ok = ~done & feas & jnp.isfinite(ft) & (ft <= f0 + 1.0e-4 * alpha * slope)
                return 0.5 * alpha, jnp.where(ok, trial, best_z), done | ok

            _alpha, z_next, accepted = jax.lax.fori_loop(
                0,
                16,
                ls_body,
                (
                    jnp.asarray(1.0, dtype=dtype),
                    z,
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
            )
            return jnp.where(accepted, z_next, z)

        return jax.lax.fori_loop(0, 8, newton_step, z_curr)

    z_final = jax.lax.fori_loop(0, barrier_schedule.shape[0], stage_body, z_init)
    x_seed = z_final[:3]
    max_violation = jnp.max(
        jnp.where(
            all_mask, contract("mi,i->m", all_normals, x_seed) - all_offsets, -jnp.inf
        )
    )
    return x_seed, max_violation


def _solve_block_analytic_center(
    all_normals: Array,
    eff_offsets: Array,
    all_mask: Array,
    x_seed: Array,
    /,
    *,
    newton_iterations: int,
    tolerance: float,
) -> tuple[Array, Array, Array]:
    """Compute IFT-differentiable log-barrier analytic center and scale-invariant decrement."""
    dtype = x_seed.dtype

    def barrier_gradient(x: Array) -> Array:
        slacks = eff_offsets - contract("mi,i->m", all_normals, x)
        inv_s = jnp.where(all_mask, 1.0 / jnp.maximum(slacks, 1.0e-30), 0.0)
        return contract("m,mi->i", inv_s, all_normals)

    def barrier_newton_step(x: Array) -> tuple[Array, Array, Array]:
        slacks = eff_offsets - contract("mi,i->m", all_normals, x)
        inv_s = jnp.where(all_mask, 1.0 / jnp.maximum(slacks, 1.0e-30), 0.0)
        inv_s2 = inv_s * inv_s
        grad = contract("m,mi->i", inv_s, all_normals)
        hess = contract("m,mi,mj->ij", inv_s2, all_normals, all_normals)
        # Symmetric Jacobi equilibration preserves SPD structure and Newton decrement
        # even for high-aspect-ratio slabs with tiny overlap slacks.
        diag_scale = jnp.maximum(_safe_sqrt(jnp.diag(hess)), 1.0e-15)
        scaled_hess = hess / (diag_scale[:, None] * diag_scale[None, :])
        scaled_rhs = -grad / diag_scale
        solved = solve_small_linear(_SMALL_SOLVE_3, scaled_hess, scaled_rhs)
        ok = jnp.all(solved.successful) & jnp.all(jnp.isfinite(solved.value))
        step = jnp.where(ok, solved.value / diag_scale, jnp.zeros_like(x))
        decrement = _safe_sqrt(-jnp.dot(grad, step))
        return step, decrement, ok

    def solve_analytic_center(
        residual_fn: Callable[[Array], Array], guess: Array
    ) -> Array:
        del residual_fn

        def barrier_value(x: Array) -> tuple[Array, Array]:
            slacks = eff_offsets - contract("mi,i->m", all_normals, x)
            feasible = jnp.all(~all_mask | (slacks > 0.0))
            safe_slacks = jnp.where(all_mask, jnp.maximum(slacks, 1.0e-30), 1.0)
            return -jnp.sum(jnp.where(all_mask, jnp.log(safe_slacks), 0.0)), feasible

        def step_body(_step: int, x: Array) -> Array:
            step, decrement, _ok = barrier_newton_step(x)
            grad = barrier_gradient(x)
            f0, _feas0 = barrier_value(x)
            slope = jnp.dot(grad, step)

            def ls_body(
                _ls: int, carry: tuple[Array, Array, Array]
            ) -> tuple[Array, Array, Array]:
                alpha, best_x, done = carry
                trial = x + alpha * step
                ft, feas = barrier_value(trial)
                ok = ~done & feas & jnp.isfinite(ft) & (ft <= f0 + 1.0e-4 * alpha * slope)
                return 0.5 * alpha, jnp.where(ok, trial, best_x), done | ok

            _alpha, candidate, accepted = jax.lax.fori_loop(
                0,
                18,
                ls_body,
                (
                    jnp.asarray(1.0, dtype=dtype),
                    x,
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
            )
            converged = decrement <= tolerance
            return jnp.where(converged | ~accepted, x, candidate)

        return jax.lax.fori_loop(0, newton_iterations, step_body, guess)

    def tangent_solve(linearize: Callable[[Array], Array], rhs: Array) -> Array:
        return _custom_small_linear_solve(_SMALL_SOLVE_3, linearize, rhs)

    analytic_center = custom_root(
        barrier_gradient,
        jax.lax.stop_gradient(x_seed),
        solve_analytic_center,
        tangent_solve,
    )
    _, newton_decrement, solve_ok = barrier_newton_step(analytic_center)
    return analytic_center, newton_decrement, solve_ok


def _block_chord_overlap_and_joint_properties(
    analytic_center: Array,
    normal: Array,
    overlapping: Array,
    max_violation: Array,
    left_normals: Array,
    left_offsets: Array,
    left_mask: Array,
    left_slacks: Array,
    left_cohesion: Array,
    left_friction: Array,
    left_kn: Array,
    left_ks: Array,
    right_normals: Array,
    right_offsets: Array,
    right_mask: Array,
    right_slacks: Array,
    right_cohesion: Array,
    right_friction: Array,
    right_kn: Array,
    right_ks: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Compute active interacting faces, exact chord overlap, and rock-joint properties."""
    left_active_face = jnp.argmin(jnp.where(left_mask, left_slacks, jnp.inf)).astype(
        jnp.int32
    )
    right_active_face = jnp.argmin(jnp.where(right_mask, right_slacks, jnp.inf)).astype(
        jnp.int32
    )

    # Exact chord overlap depth along contact normal through analytic center.
    left_true_slacks = left_offsets - contract("mi,i->m", left_normals, analytic_center)
    right_true_slacks = right_offsets - contract(
        "mi,i->m", right_normals, analytic_center
    )
    left_denom = contract("mi,i->m", left_normals, -normal)
    right_denom = contract("mi,i->m", right_normals, normal)
    t_left = jnp.min(
        jnp.where(
            left_mask & (left_denom > 1.0e-12),
            jnp.maximum(left_true_slacks, 0.0) / jnp.maximum(left_denom, 1.0e-12),
            jnp.inf,
        )
    )
    t_right = jnp.min(
        jnp.where(
            right_mask & (right_denom > 1.0e-12),
            jnp.maximum(right_true_slacks, 0.0) / jnp.maximum(right_denom, 1.0e-12),
            jnp.inf,
        )
    )
    chord_overlap = jnp.where(
        jnp.isfinite(t_left) & jnp.isfinite(t_right),
        jnp.maximum(t_left + t_right, 0.0),
        0.0,
    )
    overlap = jnp.where(overlapping, chord_overlap, 0.0)
    gap = jnp.where(overlapping, -chord_overlap, 2.0 * jnp.maximum(max_violation, 0.0))

    c_l = left_cohesion[left_active_face]
    c_r = right_cohesion[right_active_face]
    mu_l = left_friction[left_active_face]
    mu_r = right_friction[right_active_face]
    kn_l = left_kn[left_active_face]
    kn_r = right_kn[right_active_face]
    ks_l = left_ks[left_active_face]
    ks_r = right_ks[right_active_face]

    cohesion = jnp.minimum(c_l, c_r)
    friction = jnp.minimum(mu_l, mu_r)
    normal_stiffness = 2.0 * kn_l * kn_r / jnp.maximum(kn_l + kn_r, 1.0e-30)
    shear_stiffness = jnp.where(
        (ks_l + ks_r) > 0.0,
        2.0 * ks_l * ks_r / jnp.maximum(ks_l + ks_r, 1.0e-30),
        0.0,
    )
    normal_force = (normal_stiffness * overlap) * normal
    return (
        overlap,
        gap,
        left_active_face,
        right_active_face,
        cohesion,
        friction,
        normal_stiffness,
        shear_stiffness,
        normal_force,
    )


def _solve_potential_block_pair(
    left_center: Array,
    left_rotation: Array,
    left_normals_local: Array,
    left_offsets_local: Array,
    left_mask: Array,
    left_cohesion: Array,
    left_friction: Array,
    left_kn: Array,
    left_ks: Array,
    right_center: Array,
    right_rotation: Array,
    right_normals_local: Array,
    right_offsets_local: Array,
    right_mask: Array,
    right_cohesion: Array,
    right_friction: Array,
    right_kn: Array,
    right_ks: Array,
    /,
    *,
    newton_iterations: int,
    tolerance: float,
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
    Array,
    Array,
    Array,
]:
    dtype = left_center.dtype
    left_normals = contract("ij,mj->mi", left_rotation, left_normals_local)
    left_offsets = left_offsets_local + contract("mi,i->m", left_normals, left_center)
    right_normals = contract("ij,mj->mi", right_rotation, right_normals_local)
    right_offsets = right_offsets_local + contract("mi,i->m", right_normals, right_center)

    all_normals = jnp.concatenate((left_normals, right_normals), axis=0)
    all_offsets = jnp.concatenate((left_offsets, right_offsets), axis=0)
    all_mask = jnp.concatenate((left_mask, right_mask), axis=0)

    char_scale = jnp.maximum(
        jnp.max(
            jnp.where(
                all_mask,
                jnp.concatenate((left_offsets_local, right_offsets_local), axis=0),
                0.0,
            )
        ),
        1.0e-6,
    )
    x_mid = 0.5 * (left_center + right_center)
    x_seed, max_violation = _phase1_chebyshev_seed(
        all_normals, all_offsets, all_mask, x_mid, char_scale
    )
    overlapping = max_violation < -1.0e-12
    # Shift offsets only for separated blocks so Phase II stays strictly interior and NaN-free.
    safe_shift = jnp.where(
        overlapping,
        jnp.asarray(0.0, dtype=dtype),
        jnp.maximum(max_violation, 0.0) + 0.1 * char_scale,
    )
    eff_offsets = all_offsets + jax.lax.stop_gradient(safe_shift)
    analytic_center, newton_decrement, solve_ok = _solve_block_analytic_center(
        all_normals,
        eff_offsets,
        all_mask,
        x_seed,
        newton_iterations=newton_iterations,
        tolerance=tolerance,
    )

    left_slacks = (left_offsets + jax.lax.stop_gradient(safe_shift)) - contract(
        "mi,i->m", left_normals, analytic_center
    )
    right_slacks = (right_offsets + jax.lax.stop_gradient(safe_shift)) - contract(
        "mi,i->m", right_normals, analytic_center
    )
    left_weights = jnp.where(left_mask, 1.0 / jnp.maximum(left_slacks, 1.0e-30), 0.0)
    right_weights = jnp.where(right_mask, 1.0 / jnp.maximum(right_slacks, 1.0e-30), 0.0)
    v_left = contract("m,mi->i", left_weights, left_normals)
    v_right = contract("m,mi->i", right_weights, right_normals)

    # Normal points from right (B) to left (A).
    raw_normal = v_right - v_left
    raw_norm = _safe_norm(raw_normal)
    fallback_dir = left_center - right_center
    fallback_norm = _safe_norm(fallback_dir)
    fallback_unit = jnp.where(
        fallback_norm > 1.0e-30,
        fallback_dir / jnp.where(fallback_norm > 1.0e-30, fallback_norm, 1.0),
        jnp.asarray([1.0, 0.0, 0.0], dtype=dtype),
    )
    normal = jnp.where(
        raw_norm > 1.0e-14,
        raw_normal / jnp.where(raw_norm > 1.0e-14, raw_norm, 1.0),
        fallback_unit,
    )

    (
        overlap,
        gap,
        left_active_face,
        right_active_face,
        cohesion,
        friction,
        normal_stiffness,
        shear_stiffness,
        normal_force,
    ) = _block_chord_overlap_and_joint_properties(
        analytic_center,
        normal,
        overlapping,
        max_violation,
        left_normals,
        left_offsets,
        left_mask,
        left_slacks,
        left_cohesion,
        left_friction,
        left_kn,
        left_ks,
        right_normals,
        right_offsets,
        right_mask,
        right_slacks,
        right_cohesion,
        right_friction,
        right_kn,
        right_ks,
    )
    contact_point = jnp.where(overlapping, analytic_center, x_seed)
    converged = (
        solve_ok
        & jnp.isfinite(newton_decrement)
        & (newton_decrement <= max(tolerance * 100.0, 1.0e-6))
        & jnp.all(jnp.isfinite(contact_point))
        & jnp.all(jnp.isfinite(normal))
        & jnp.isfinite(gap)
    )
    return (
        contact_point,
        normal,
        overlap,
        gap,
        overlapping,
        left_active_face,
        right_active_face,
        cohesion,
        friction,
        normal_stiffness,
        shear_stiffness,
        normal_force,
        converged,
    )


def resolve_potential_block_contacts(
    plan: PotentialBlockShapePlan,
    positions: ArrayLike,
    orientations: ArrayLike,
    left_indices: ArrayLike,
    right_indices: ArrayLike,
    /,
) -> PotentialBlockContactResult:
    """Resolve batched sharp-edged convex rock-block contacts via 3x3 SPD analytic center."""
    if not isinstance(plan, PotentialBlockShapePlan):
        raise TypeError("plan must be a PotentialBlockShapePlan.")
    pos = jnp.asarray(positions, dtype=plan.plane_normals.dtype)
    ori = jnp.asarray(orientations, dtype=plan.plane_normals.dtype)
    left = jnp.asarray(left_indices, dtype=jnp.int32)
    right = jnp.asarray(right_indices, dtype=jnp.int32)
    if pos.shape != (plan.body_count, 3) or ori.shape != (plan.body_count, 4):
        raise ValueError("positions/orientations do not match plan body capacity.")
    if left.ndim != 1 or left.shape != right.shape:
        raise ValueError("left_indices and right_indices must be matching rank-1 arrays.")

    rotations = quaternion_rotation_matrix(ori)

    def resolve_one(
        lc: Array,
        lr: Array,
        ln: Array,
        lo: Array,
        lm: Array,
        lcoh: Array,
        lfric: Array,
        lkn: Array,
        lks: Array,
        rc: Array,
        rr: Array,
        rn: Array,
        ro: Array,
        rm: Array,
        rcoh: Array,
        rfric: Array,
        rkn: Array,
        rks: Array,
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
        Array,
        Array,
        Array,
    ]:
        return _solve_potential_block_pair(
            lc,
            lr,
            ln,
            lo,
            lm,
            lcoh,
            lfric,
            lkn,
            lks,
            rc,
            rr,
            rn,
            ro,
            rm,
            rcoh,
            rfric,
            rkn,
            rks,
            newton_iterations=plan.newton_iterations,
            tolerance=plan.tolerance,
        )

    (
        point,
        normal,
        overlap,
        gap,
        overlapping,
        left_face,
        right_face,
        cohesion,
        friction,
        kn,
        ks,
        normal_force,
        converged,
    ) = jax.vmap(resolve_one)(
        pos[left],
        rotations[left],
        plan.plane_normals[left],
        plan.plane_offsets[left],
        plan.plane_mask[left],
        plan.face_cohesion[left],
        plan.face_friction[left],
        plan.face_normal_stiffness[left],
        plan.face_shear_stiffness[left],
        pos[right],
        rotations[right],
        plan.plane_normals[right],
        plan.plane_offsets[right],
        plan.plane_mask[right],
        plan.face_cohesion[right],
        plan.face_friction[right],
        plan.face_normal_stiffness[right],
        plan.face_shear_stiffness[right],
    )
    return PotentialBlockContactResult(
        point,
        normal,
        overlap,
        gap,
        overlapping,
        left_face,
        right_face,
        cohesion,
        friction,
        kn,
        ks,
        normal_force,
        converged,
        plan.plan_id,
    )


__all__ = [
    "PotentialBlockContactResult",
    "PotentialBlockShapePlan",
    "PotentialParticleContactResult",
    "PotentialParticleShapePlan",
    "resolve_potential_block_contacts",
    "resolve_potential_particle_contacts",
]
