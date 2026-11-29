#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact closed-form Irving–Kirkwood coarse-graining, Weinhart boundary splitting, and micromechanics.

Implements analytical line integrals ``I_ij(r) = int_0^1 phi(r - (x_i + s l_ij)) ds``
without numerical quadrature bias for Gaussian, compact polynomial, and Lucy kernels,
alongside continuum field evaluation, Satake fabric tensors, spatial PSD moments,
per-body Love–Weber stresses, Weinhart exact boundary traction splitting, and
Kruyt/Guo analytical Voigt micromechanical tangent stiffness.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse


CoarseGrainingKernelKind: TypeAlias = Literal["polynomial", "gaussian", "lucy"]


def _safe_sqrt(value: Array, /) -> Array:
    """Reverse-mode AD-safe square root returning zero for nonpositive inputs."""
    pos = value > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, value, 1.0)), 0.0)


def _kernel_normalization(
    kernel: CoarseGrainingKernelKind, width: float, dim: int, /
) -> float:
    match kernel:
        case "gaussian":
            return (2.0 * math.pi * width * width) ** (-0.5 * dim)
        case "polynomial":
            return (
                3.0 / (math.pi * width * width)
                if dim == 2
                else 105.0 / (32.0 * math.pi * (width**3))
            )
        case "lucy":
            return (
                5.0 / (math.pi * width * width)
                if dim == 2
                else 105.0 / (16.0 * math.pi * (width**3))
            )
        case _:
            assert_never(kernel)


def _eval_kernel_value(
    kernel: CoarseGrainingKernelKind,
    width: float,
    dim: int,
    displacement: Array,
    /,
) -> Array:
    """Evaluate normalized radial coarse-graining kernel ``phi(r)``."""
    c_norm = _kernel_normalization(kernel, width, dim)
    r_sq = jnp.sum(displacement * displacement, axis=-1)
    inv_w2 = 1.0 / (width * width)
    match kernel:
        case "gaussian":
            return c_norm * jnp.exp(-0.5 * r_sq * inv_w2)
        case "polynomial":
            u_sq = r_sq * inv_w2
            inside = u_sq < 1.0
            term = jnp.where(inside, 1.0 - u_sq, 0.0)
            return c_norm * (term * term)
        case "lucy":
            s = _safe_sqrt(r_sq) / width
            inside = s < 1.0
            om = jnp.where(inside, 1.0 - s, 0.0)
            return jnp.where(inside, c_norm * (1.0 + 3.0 * s) * (om**3), 0.0)
        case _:
            assert_never(kernel)


def _eval_kernel_gradient(
    kernel: CoarseGrainingKernelKind,
    width: float,
    dim: int,
    displacement: Array,
    /,
) -> Array:
    """Evaluate exact analytical spatial gradient ``grad_r phi(r)``."""
    c_norm = _kernel_normalization(kernel, width, dim)
    r_sq = jnp.sum(displacement * displacement, axis=-1)
    inv_w2 = 1.0 / (width * width)
    match kernel:
        case "gaussian":
            phi = c_norm * jnp.exp(-0.5 * r_sq * inv_w2)
            return (-inv_w2 * phi)[..., None] * displacement
        case "polynomial":
            u_sq = r_sq * inv_w2
            inside = u_sq < 1.0
            factor = jnp.where(inside, -4.0 * c_norm * inv_w2 * (1.0 - u_sq), 0.0)
            return factor[..., None] * displacement
        case "lucy":
            s = _safe_sqrt(r_sq) / width
            inside = s < 1.0
            om = jnp.where(inside, 1.0 - s, 0.0)
            factor = jnp.where(inside, -12.0 * c_norm * inv_w2 * (om * om), 0.0)
            return factor[..., None] * displacement
        case _:
            assert_never(kernel)


def _stable_erf_diff(a: Array, b: Array, /) -> Array:
    """Compute ``erf(b) - erf(a)`` for ``b >= a`` without tail cancellation."""
    both_pos = a > 0.0
    both_neg = b < 0.0
    pos_diff = jax.scipy.special.erfc(jnp.maximum(a, 0.0)) - jax.scipy.special.erfc(
        jnp.maximum(b, 0.0)
    )
    neg_diff = jax.scipy.special.erfc(jnp.maximum(-b, 0.0)) - jax.scipy.special.erfc(
        jnp.maximum(-a, 0.0)
    )
    straddle = jax.scipy.special.erf(b) - jax.scipy.special.erf(a)
    return jnp.where(both_pos, pos_diff, jnp.where(both_neg, neg_diff, straddle))


def _poly_primitive(t: Array, alpha: Array, inv_w2: float, /) -> Array:
    """Analytical primitive of ``(alpha - t^2 / w^2)^2`` with respect to ``t``."""
    t2 = t * t
    t3 = t2 * t
    t5 = t3 * t2
    return (
        (alpha * alpha) * t
        - (2.0 * alpha * inv_w2 / 3.0) * t3
        + (inv_w2 * inv_w2 / 5.0) * t5
    )


def _lucy_primitive(u: Array, c: Array, /) -> Array:
    """Analytical primitive of ``1 - 6 rho^2 + 8 rho^3 - 3 rho^4``, ``rho = sqrt(c^2 + u^2)``."""
    c2 = c * c
    c4 = c2 * c2
    u2 = u * u
    u3 = u2 * u
    u5 = u3 * u2
    rho_sq = c2 + u2
    rho = _safe_sqrt(rho_sq)
    poly_part = (1.0 - 6.0 * c2 - 3.0 * c4) * u - 2.0 * (1.0 + c2) * u3 - 0.6 * u5
    safe_c = jnp.where(c > 0.0, c, 1.0)
    arcsinh_term = jnp.where(c > 0.0, 3.0 * c4 * jnp.arcsinh(u / safe_c), 0.0)
    odd_part = 2.0 * u * rho_sq * rho + 3.0 * c2 * u * rho + arcsinh_term
    return poly_part + odd_part


def _eval_line_integral(
    kernel: CoarseGrainingKernelKind,
    width: float,
    dim: int,
    probe_points: Array,
    start_points: Array,
    end_points: Array,
    /,
) -> Array:
    """Exact analytical Irving–Kirkwood integral ``int_0^1 phi(r - (x_a + s (x_b - x_a))) ds``.

    Returns shape ``(P, C)`` for ``probe_points (P, d)`` and segments ``(C, d)``.
    """
    dtype = probe_points.dtype
    branch = end_points - start_points
    length_sq = jnp.sum(branch * branch, axis=-1)
    tiny = jnp.finfo(dtype).tiny
    nonzero = length_sq > tiny
    length = jnp.sqrt(jnp.where(nonzero, length_sq, 1.0))
    unit = branch / length[:, None]

    # d0[p, c, k] = r[p, k] - start[c, k]
    d0 = probe_points[:, None, :] - start_points[None, :, :]
    d0_sq = jnp.sum(d0 * d0, axis=-1)
    s_proj = contract("pck,ck->pc", d0, unit)
    q_sq = jnp.maximum(d0_sq - s_proj * s_proj, 0.0)
    t0 = -s_proj
    t1 = length[None, :] - s_proj
    c_norm = _kernel_normalization(kernel, width, dim)
    point_fallback = _eval_kernel_value(kernel, width, dim, d0)

    match kernel:
        case "gaussian":
            inv_sqrt2_w = 1.0 / (math.sqrt(2.0) * width)
            erf_delta = _stable_erf_diff(t0 * inv_sqrt2_w, t1 * inv_sqrt2_w)
            transverse_norm = (2.0 * math.pi * width * width) ** (-0.5 * (dim - 1))
            integral = (
                (0.5 * transverse_norm / length[None, :])
                * jnp.exp(-0.5 * q_sq / (width * width))
                * erf_delta
            )
            return jnp.where(nonzero[None, :], integral, point_fallback)
        case "polynomial":
            w2 = width * width
            inv_w2 = 1.0 / w2
            t_lim_sq = jnp.maximum(w2 - q_sq, 0.0)
            t_lim = _safe_sqrt(t_lim_sq)
            a = jnp.clip(t0, -t_lim, t_lim)
            b = jnp.clip(t1, -t_lim, t_lim)
            alpha = t_lim_sq * inv_w2
            raw = _poly_primitive(b, alpha, inv_w2) - _poly_primitive(a, alpha, inv_w2)
            integral = jnp.where(q_sq < w2, (c_norm / length[None, :]) * raw, 0.0)
            return jnp.where(nonzero[None, :], integral, point_fallback)
        case "lucy":
            inv_w = 1.0 / width
            c = _safe_sqrt(q_sq) * inv_w
            u_lim = _safe_sqrt(1.0 - c * c)
            u0 = jnp.clip(t0 * inv_w, -u_lim, u_lim)
            u1 = jnp.clip(t1 * inv_w, -u_lim, u_lim)
            raw = _lucy_primitive(u1, c) - _lucy_primitive(u0, c)
            integral = jnp.where(c < 1.0, (c_norm * width / length[None, :]) * raw, 0.0)
            return jnp.where(nonzero[None, :], integral, point_fallback)
        case _:
            assert_never(kernel)


@final
class CoarseGrainedFields(StrictModule):
    """Continuum macroscopic fields reconstructed by exact Irving–Kirkwood coarse-graining."""

    density: Array
    momentum: Array
    velocity: Array
    velocity_gradient: Array
    kinetic_stress: Array
    contact_stress: Array
    total_stress: Array
    fabric_tensor: Array
    contact_density: Array
    liquid_bridge_density: Array
    psd_number_density: Array
    psd_mean_radius: Array
    psd_radius_variance: Array
    psd_sauter_diameter: Array
    per_body_love_weber_stress: Array | None
    successful: Array


@final
class WeinhartBoundaryEvaluation(StrictModule):
    """Weinhart exact boundary-traction stress splitting preserving wall momentum balance."""

    interior_contact_stress: Array
    wall_contact_stress: Array
    total_contact_stress: Array
    boundary_traction_density: Array
    successful: Array


@final
class IrvingKirkwoodCoarseGrainingPlan(StrictModule, NonTrainableState):
    """Exact closed-form Irving–Kirkwood coarse-graining plan.

    Evaluates macroscopic continuum fields, Satake fabric tensors, spatial PSD
    moments, liquid-bridge densities, per-body Love–Weber stresses, and Weinhart
    boundary-traction splitting using closed-form analytical line integrals.
    """

    kernel: CoarseGrainingKernelKind = eqx.field(static=True)
    width: float = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        width: float,
        /,
        *,
        kernel: CoarseGrainingKernelKind = "lucy",
        ambient_dimension: int = 3,
    ) -> None:
        w = float(width)
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError("Coarse-graining width must be finite and positive.")
        selected = parse(kernel, CoarseGrainingKernelKind, "kernel")
        dim = int(ambient_dimension)
        if dim not in (2, 3):
            raise ValueError("ambient_dimension must be 2 or 3.")
        self.kernel = selected
        self.width = w
        self.ambient_dimension = dim
        self.plan_id = canonical_fingerprint(
            {
                "kind": "irving-kirkwood-coarse-graining",
                "kernel": selected,
                "width": w,
                "ambient_dimension": dim,
            }
        )

    def kernel_value(self, displacement: ArrayLike, /) -> Array:
        """Evaluate normalized radial kernel ``phi(r)`` at displacement vectors ``(..., d)``."""
        disp = jnp.asarray(displacement)
        if disp.ndim < 1 or disp.shape[-1] != self.ambient_dimension:
            raise ValueError("displacement must end in ambient_dimension.")
        return _eval_kernel_value(self.kernel, self.width, self.ambient_dimension, disp)

    def kernel_gradient(self, displacement: ArrayLike, /) -> Array:
        """Evaluate exact spatial gradient ``grad_r phi(r)`` at displacement vectors ``(..., d)``."""
        disp = jnp.asarray(displacement)
        if disp.ndim < 1 or disp.shape[-1] != self.ambient_dimension:
            raise ValueError("displacement must end in ambient_dimension.")
        return _eval_kernel_gradient(
            self.kernel, self.width, self.ambient_dimension, disp
        )

    def line_integral(
        self,
        probe_points: ArrayLike,
        start_points: ArrayLike,
        end_points: ArrayLike,
        /,
    ) -> Array:
        """Closed-form line integral ``I_ij(r) = int_0^1 phi(r - (x_i + s (x_j - x_i))) ds``."""
        probes = jnp.asarray(probe_points)
        dtype = probes.dtype
        start = jnp.asarray(start_points, dtype=dtype)
        end = jnp.asarray(end_points, dtype=dtype)
        dim = self.ambient_dimension
        if probes.ndim != 2 or probes.shape[1] != dim:
            raise ValueError(f"probe_points must have shape (P, {dim}).")
        if start.ndim != 2 or start.shape[1] != dim or end.shape != start.shape:
            raise ValueError(f"start_points and end_points must have shape (C, {dim}).")
        if start.shape[0] == 0:
            return jnp.zeros((probes.shape[0], 0), dtype=dtype)
        return _eval_line_integral(self.kernel, self.width, dim, probes, start, end)

    def evaluate_fields(
        self,
        probe_points: ArrayLike,
        particle_positions: ArrayLike,
        particle_velocities: ArrayLike,
        particle_masses: ArrayLike,
        particle_radii: ArrayLike,
        /,
        *,
        contact_left_indices: ArrayLike | None = None,
        contact_right_indices: ArrayLike | None = None,
        contact_forces: ArrayLike | None = None,
        contact_active: ArrayLike | None = None,
        bridge_volumes: ArrayLike | None = None,
        particle_active: ArrayLike | None = None,
        compute_love_weber: bool = True,
    ) -> CoarseGrainedFields:
        """Evaluate continuum density, velocity, grad(v), stress, fabric, PSD, and Love–Weber."""
        probes = jnp.asarray(probe_points)
        dtype = probes.dtype
        pos = jnp.asarray(particle_positions, dtype=dtype)
        vel = jnp.asarray(particle_velocities, dtype=dtype)
        mass = jnp.asarray(particle_masses, dtype=dtype)
        radii = jnp.asarray(particle_radii, dtype=dtype)
        dim = self.ambient_dimension
        if probes.ndim != 2 or probes.shape[1] != dim:
            raise ValueError(f"probe_points must have shape (P, {dim}).")
        n_p = pos.shape[0]
        if (
            pos.shape != (n_p, dim)
            or vel.shape != (n_p, dim)
            or mass.shape != (n_p,)
            or radii.shape != (n_p,)
        ):
            raise ValueError("Particle field arrays have incompatible shapes.")
        p_act = (
            jnp.ones((n_p,), dtype=jnp.bool_)
            if particle_active is None
            else jnp.asarray(particle_active, dtype=jnp.bool_)
        )
        m_act = jnp.where(p_act, mass, 0.0)
        r_act = jnp.where(p_act, radii, 0.0)
        w_act = p_act.astype(dtype)

        # Kernel weights phi[p, i] and gradients gphi[p, i, k]
        disp = probes[:, None, :] - pos[None, :, :]
        phi = _eval_kernel_value(self.kernel, self.width, dim, disp)
        gphi = _eval_kernel_gradient(self.kernel, self.width, dim, disp)

        density = contract("pi,i->p", phi, m_act)
        momentum = contract("pi,i,ik->pk", phi, m_act, vel)
        safe_rho = jnp.where(density > 0.0, density, 1.0)
        velocity = jnp.where(density[:, None] > 0.0, momentum / safe_rho[:, None], 0.0)

        # Exact velocity gradient: grad v = (grad p - v otimes grad rho) / rho
        grad_rho = contract("pik,i->pk", gphi, m_act)
        grad_p = contract("pij,i,ik->pkj", gphi, m_act, vel)
        vel_grad = jnp.where(
            density[:, None, None] > 0.0,
            (grad_p - contract("pk,pj->pkj", velocity, grad_rho))
            / safe_rho[:, None, None],
            0.0,
        )

        # Kinetic stress: -sum_i m_i (v_i - v(r)) otimes (v_i - v(r)) phi(r - x_i)
        peculiar = vel[None, :, :] - velocity[:, None, :]
        kin_stress = -contract("pi,i,pik,pij->pkj", phi, m_act, peculiar, peculiar)

        # Spatial PSD moments M_0, M_1, M_2, M_3
        m0 = contract("pi,i->p", phi, w_act)
        m1 = contract("pi,i->p", phi, w_act * r_act)
        m2 = contract("pi,i->p", phi, w_act * (r_act**2))
        m3 = contract("pi,i->p", phi, w_act * (r_act**3))
        safe_m0 = jnp.where(m0 > 0.0, m0, 1.0)
        mean_r = jnp.where(m0 > 0.0, m1 / safe_m0, 0.0)
        var_r = jnp.where(m0 > 0.0, jnp.maximum(m2 / safe_m0 - mean_r * mean_r, 0.0), 0.0)
        safe_m2 = jnp.where(m2 > 0.0, m2, 1.0)
        d32 = jnp.where(m2 > 0.0, 2.0 * m3 / safe_m2, 0.0)

        n_probes = probes.shape[0]
        con_stress = jnp.zeros((n_probes, dim, dim), dtype=dtype)
        fabric = jnp.zeros((n_probes, dim, dim), dtype=dtype)
        con_density = jnp.zeros((n_probes,), dtype=dtype)
        liq_density = jnp.zeros((n_probes,), dtype=dtype)
        love_weber: Array | None = (
            jnp.zeros((n_p, dim, dim), dtype=dtype) if compute_love_weber else None
        )

        if contact_forces is not None:
            if contact_left_indices is None or contact_right_indices is None:
                raise ValueError(
                    "contact_forces requires contact_left_indices and contact_right_indices."
                )
            left = jnp.asarray(contact_left_indices, dtype=jnp.int32)
            right = jnp.asarray(contact_right_indices, dtype=jnp.int32)
            forces = jnp.asarray(contact_forces, dtype=dtype)
            n_c = left.shape[0]
            if right.shape != (n_c,) or forces.shape != (n_c, dim):
                raise ValueError("Contact indices and forces have incompatible shapes.")
            c_act = (
                jnp.ones((n_c,), dtype=jnp.bool_)
                if contact_active is None
                else jnp.asarray(contact_active, dtype=jnp.bool_)
            )
            if n_c > 0:
                x_left = pos[left]
                x_right = pos[right]
                branch = x_left - x_right
                line_w = _eval_line_integral(
                    self.kernel, self.width, dim, probes, x_right, x_left
                )
                f_act = jnp.where(c_act[:, None], forces, 0.0)
                con_stress = -contract("pc,ci,cj->pij", line_w, f_act, branch)

                b_sq = jnp.sum(branch * branch, axis=-1)
                b_pos = b_sq > jnp.finfo(dtype).tiny
                b_len = jnp.where(b_pos, jnp.sqrt(jnp.where(b_pos, b_sq, 1.0)), 1.0)
                normal = jnp.where((c_act & b_pos)[:, None], branch / b_len[:, None], 0.0)
                w_c = jnp.where(c_act, 1.0, 0.0)
                con_density = contract("pc,c->p", line_w, w_c)
                raw_fab = contract("pc,c,ci,cj->pij", line_w, w_c, normal, normal)
                safe_cd = jnp.where(con_density > 0.0, con_density, 1.0)
                fabric = jnp.where(
                    con_density[:, None, None] > 0.0,
                    raw_fab / safe_cd[:, None, None],
                    0.0,
                )
                if bridge_volumes is not None:
                    b_vol = jnp.asarray(bridge_volumes, dtype=dtype)
                    if b_vol.shape != (n_c,):
                        raise ValueError("bridge_volumes must match contact count.")
                    liq_density = contract(
                        "pc,c->p", line_w, jnp.where(c_act, b_vol, 0.0)
                    )

                if compute_love_weber:
                    r_l = radii[left]
                    r_r = radii[right]
                    r_sum = jnp.where(r_l + r_r > 0.0, r_l + r_r, 1.0)
                    # Contact point divides branch proportionally to particle radii.
                    arm_l = -(r_l / r_sum)[:, None] * branch
                    arm_r = (r_r / r_sum)[:, None] * branch
                    virial_l = contract("ci,cj->cij", f_act, arm_l)
                    virial_r = contract("ci,cj->cij", -f_act, arm_r)
                    body_virial = (
                        jnp.zeros((n_p, dim, dim), dtype=dtype)
                        .at[left]
                        .add(virial_l)
                        .at[right]
                        .add(virial_r)
                    )
                    p_vol = (
                        (4.0 / 3.0) * jnp.pi * (r_act**3)
                        if dim == 3
                        else jnp.pi * (r_act**2)
                    )
                    safe_pvol = jnp.where(p_vol > 0.0, p_vol, 1.0)
                    love_weber = jnp.where(
                        (p_act & (p_vol > 0.0))[:, None, None],
                        body_virial / safe_pvol[:, None, None],
                        0.0,
                    )

        total_stress = kin_stress + con_stress
        successful = (
            jnp.all(jnp.isfinite(density))
            & jnp.all(jnp.isfinite(velocity))
            & jnp.all(jnp.isfinite(vel_grad))
            & jnp.all(jnp.isfinite(total_stress))
            & jnp.all(jnp.isfinite(fabric))
        )
        return CoarseGrainedFields(
            density=density,
            momentum=momentum,
            velocity=velocity,
            velocity_gradient=vel_grad,
            kinetic_stress=kin_stress,
            contact_stress=con_stress,
            total_stress=total_stress,
            fabric_tensor=fabric,
            contact_density=con_density,
            liquid_bridge_density=liq_density,
            psd_number_density=m0,
            psd_mean_radius=mean_r,
            psd_radius_variance=var_r,
            psd_sauter_diameter=d32,
            per_body_love_weber_stress=love_weber,
            successful=successful,
        )

    def evaluate_boundary_traction_stress(
        self,
        probe_points: ArrayLike,
        *,
        interior_left_positions: ArrayLike,
        interior_right_positions: ArrayLike,
        interior_forces: ArrayLike,
        wall_particle_positions: ArrayLike,
        wall_contact_positions: ArrayLike,
        wall_forces_on_particles: ArrayLike,
        interior_active: ArrayLike | None = None,
        wall_active: ArrayLike | None = None,
    ) -> WeinhartBoundaryEvaluation:
        """Weinhart (2012) exact boundary traction splitting for wall-bounded granular flow.

        Splits particle-wall contact branches terminating at wall contact points
        ``x_w`` so ``div_r(sigma_total) + t_b(r) == sum_i F_{contact,i} phi(r - x_i)``
        holds identically right up to solid walls.
        """
        probes = jnp.asarray(probe_points)
        dtype = probes.dtype
        dim = self.ambient_dimension
        if probes.ndim != 2 or probes.shape[1] != dim:
            raise ValueError(f"probe_points must have shape (P, {dim}).")
        x_il = jnp.asarray(interior_left_positions, dtype=dtype)
        x_ir = jnp.asarray(interior_right_positions, dtype=dtype)
        f_int = jnp.asarray(interior_forces, dtype=dtype)
        x_wp = jnp.asarray(wall_particle_positions, dtype=dtype)
        x_wc = jnp.asarray(wall_contact_positions, dtype=dtype)
        f_wall = jnp.asarray(wall_forces_on_particles, dtype=dtype)
        if (
            x_il.ndim != 2
            or x_il.shape[1] != dim
            or x_ir.shape != x_il.shape
            or f_int.shape != x_il.shape
        ):
            raise ValueError("Interior contact arrays have incompatible shapes.")
        if (
            x_wp.ndim != 2
            or x_wp.shape[1] != dim
            or x_wc.shape != x_wp.shape
            or f_wall.shape != x_wp.shape
        ):
            raise ValueError("Wall contact arrays have incompatible shapes.")

        n_probes = probes.shape[0]
        if x_il.shape[0] > 0:
            i_mask = (
                jnp.ones((x_il.shape[0],), dtype=jnp.bool_)
                if interior_active is None
                else jnp.asarray(interior_active, dtype=jnp.bool_)
            )
            f_i_act = jnp.where(i_mask[:, None], f_int, 0.0)
            line_int = _eval_line_integral(
                self.kernel, self.width, dim, probes, x_ir, x_il
            )
            sigma_int = -contract("pc,ci,cj->pij", line_int, f_i_act, x_il - x_ir)
        else:
            sigma_int = jnp.zeros((n_probes, dim, dim), dtype=dtype)

        if x_wp.shape[0] > 0:
            w_mask = (
                jnp.ones((x_wp.shape[0],), dtype=jnp.bool_)
                if wall_active is None
                else jnp.asarray(wall_active, dtype=jnp.bool_)
            )
            f_w_act = jnp.where(w_mask[:, None], f_wall, 0.0)
            line_wall = _eval_line_integral(
                self.kernel, self.width, dim, probes, x_wc, x_wp
            )
            sigma_wall = -contract("pc,ci,cj->pij", line_wall, f_w_act, x_wp - x_wc)
            phi_wall = _eval_kernel_value(
                self.kernel, self.width, dim, probes[:, None, :] - x_wc[None, :, :]
            )
            traction = contract("pc,ci->pi", phi_wall, f_w_act)
        else:
            sigma_wall = jnp.zeros((n_probes, dim, dim), dtype=dtype)
            traction = jnp.zeros((n_probes, dim), dtype=dtype)

        total = sigma_int + sigma_wall
        successful = jnp.all(jnp.isfinite(total)) & jnp.all(jnp.isfinite(traction))
        return WeinhartBoundaryEvaluation(
            interior_contact_stress=sigma_int,
            wall_contact_stress=sigma_wall,
            total_contact_stress=total,
            boundary_traction_density=traction,
            successful=successful,
        )


# ---------------------------------------------------------------------------
# Kruyt / Guo Analytical Micromechanical Voigt Tangent Stiffness
# ---------------------------------------------------------------------------


@final
class KruytTangentEvaluation(StrictModule):
    """4th-order analytical micromechanical tangent tensor and symmetric Voigt matrix."""

    tensor: Array
    voigt_matrix: Array
    symmetry_defect: Array
    successful: Array


def kruyt_voigt_tangent_stiffness(
    normals: ArrayLike,
    branch_lengths: ArrayLike,
    normal_stiffness: ArrayLike,
    tangential_stiffness: ArrayLike,
    volume: ArrayLike,
    /,
    *,
    active: ArrayLike | None = None,
) -> KruytTangentEvaluation:
    """Compute Kruyt/Guo micromechanical Voigt tangent stiffness ``C_ijkl`` and ``C_voigt``.

    Under the affine Voigt kinematic hypothesis,
    ``C_ijkl = (1 / V) sum_c l_c^2 [(k_n - k_t) n_i n_j n_k n_l + (k_t / 4) (d_ik n_j n_l + d_il n_j n_k + d_jk n_i n_l + d_jl n_i n_k)]``,
    which is major- and minor-symmetric and positive semi-definite whenever
    ``k_n >= 0, k_t >= 0, V > 0``.
    """
    n = jnp.asarray(normals)
    dtype = n.dtype
    lengths = jnp.asarray(branch_lengths, dtype=dtype)
    k_n = jnp.asarray(normal_stiffness, dtype=dtype)
    k_t = jnp.asarray(tangential_stiffness, dtype=dtype)
    vol = jnp.asarray(volume, dtype=dtype)
    if n.ndim != 2 or n.shape[1] not in (2, 3):
        raise ValueError("normals must have shape (C, 2) or (C, 3).")
    n_c, dim = n.shape
    if lengths.shape != (n_c,) or k_n.shape != (n_c,) or k_t.shape != (n_c,):
        raise ValueError("Contact lengths and stiffnesses must match contact count.")
    c_act = (
        jnp.ones((n_c,), dtype=jnp.bool_)
        if active is None
        else jnp.asarray(active, dtype=jnp.bool_)
    )
    if c_act.shape != (n_c,):
        raise ValueError("active mask must match contact count.")

    n_sq = jnp.sum(n * n, axis=-1)
    n_pos = n_sq > jnp.finfo(dtype).tiny
    n_len = jnp.where(n_pos, jnp.sqrt(jnp.where(n_pos, n_sq, 1.0)), 1.0)
    unit = jnp.where((c_act & n_pos)[:, None], n / n_len[:, None], 0.0)
    l2 = jnp.where(c_act, lengths * lengths, 0.0)
    w_diff = l2 * (k_n - k_t)
    w_t = 0.25 * l2 * k_t
    safe_vol = jnp.where(vol > 0.0, vol, 1.0)

    c_norm = contract("c,ci,cj,ck,cl->ijkl", w_diff, unit, unit, unit, unit)
    m_nn = contract("c,cj,cl->jl", w_t, unit, unit)
    eye = jnp.eye(dim, dtype=dtype)
    c_tang = (
        contract("ik,jl->ijkl", eye, m_nn)
        + contract("il,jk->ijkl", eye, m_nn)
        + contract("jk,il->ijkl", eye, m_nn)
        + contract("jl,ik->ijkl", eye, m_nn)
    )
    tensor = (c_norm + c_tang) / safe_vol

    if dim == 3:
        pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    else:
        pairs = ((0, 0), (1, 1), (0, 1))
    v_size = len(pairs)
    rows = [jnp.stack([tensor[i, j, k, l] for k, l in pairs]) for i, j in pairs]
    voigt_raw = jnp.stack(rows, axis=0)
    sym_defect = _safe_sqrt(jnp.sum((voigt_raw - voigt_raw.T) ** 2))
    voigt = 0.5 * (voigt_raw + voigt_raw.T)
    successful = (
        jnp.isfinite(vol)
        & (vol > 0.0)
        & jnp.all(~c_act | ((k_n >= 0.0) & (k_t >= 0.0)))
        & jnp.all(jnp.isfinite(voigt))
        & (voigt.shape == (v_size, v_size))
    )
    return KruytTangentEvaluation(
        tensor=tensor,
        voigt_matrix=voigt,
        symmetry_defect=sym_defect,
        successful=successful,
    )


__all__ = [
    "CoarseGrainedFields",
    "CoarseGrainingKernelKind",
    "IrvingKirkwoodCoarseGrainingPlan",
    "KruytTangentEvaluation",
    "WeinhartBoundaryEvaluation",
    "kruyt_voigt_tangent_stiffness",
]
