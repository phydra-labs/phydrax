#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Implicit IGA NURBS contact participant and direct exact Point-NURBS contact."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._guarantee import (
    ContactGuaranteeEvidence,
    ContactGuaranteeLevel,
)
from ...discretization.contact._iga import (
    _evaluate_nurbs_rational_basis_derivatives,
    nurbs_convex_hull_accd,
    NURBSSurfaceGeometry,
    PointNURBSProjection,
    project_point_onto_nurbs,
)
from ...discretization.contact._participant import LinearContactParticipant
from ...discretization.contact._precision import ContactPrecisionPolicy
from ...discretization.contact._surface import (
    CollisionSurfacePlan,
    PreparedCollisionSurface,
)
from ...ein import contract
from ...linalg import ArraySpace, FunctionLinearOperator
from ...typing import checked
from ..solid_mechanics._fem_dynamics import ImplicitNewmarkMethod
from ._barrier import (
    clamped_log_barrier_first_derivative,
    physical_barrier_scale,
    physical_clamped_log_barrier,
)
from ._friction import smooth_coulomb_tangent_direction
from ._implicit_participant import (
    AbstractImplicitContactParticipant,
    ContactParticipantEvaluation,
    ContactParticipantStepLimit,
)


def _greville_abscissae(knots: np.ndarray, degree: int, /) -> np.ndarray:
    control_count = knots.size - degree - 1
    return np.asarray(
        [np.mean(knots[idx + 1 : idx + degree + 1]) for idx in range(control_count)],
        dtype=np.float64,
    )


def _full_nurbs_basis_and_derivatives(
    surface: NURBSSurfaceGeometry, u: float, v: float, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Host-side exact analytic rational NURBS basis & 1st/2nd derivatives across all controls."""
    nu, nv = surface.control_shape
    n_ctrl = nu * nv
    su = surface.degree_u + 1
    sv = surface.degree_v + 1
    span_u, span_v, r00, r10, r01, r20, r11, r02 = (
        _evaluate_nurbs_rational_basis_derivatives(surface, u, v)
    )
    i0 = int(span_u) - surface.degree_u
    j0 = int(span_v) - surface.degree_v

    def scatter_local(local: Array) -> np.ndarray:
        grid = np.zeros((nu, nv), dtype=np.float64)
        grid[i0 : i0 + su, j0 : j0 + sv] = np.asarray(local, dtype=np.float64)
        return grid.reshape((n_ctrl,))

    return (
        scatter_local(r00),
        scatter_local(r10),
        scatter_local(r01),
        scatter_local(r20),
        scatter_local(r11),
        scatter_local(r02),
    )


def _nurbs_quadrature_tables(
    surface: NURBSSurfaceGeometry,
    rest_controls: np.ndarray,
    quadrature_order: int,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Gauss-Legendre quadrature tables over every active NURBS knot span."""
    ku = np.asarray(surface.knots_u, dtype=np.float64)
    kv = np.asarray(surface.knots_v, dtype=np.float64)
    u_breaks = np.unique(ku[surface.degree_u : surface.control_shape[0] + 1])
    v_breaks = np.unique(kv[surface.degree_v : surface.control_shape[1] + 1])
    roots, weights = np.polynomial.legendre.leggauss(quadrature_order)
    flat_ctrl = rest_controls.reshape((-1, 3))

    r_list: list[np.ndarray] = []
    ru_list: list[np.ndarray] = []
    rv_list: list[np.ndarray] = []
    ruu_list: list[np.ndarray] = []
    ruv_list: list[np.ndarray] = []
    rvv_list: list[np.ndarray] = []
    da_list: list[float] = []
    a0_list: list[np.ndarray] = []
    a0_inv_list: list[np.ndarray] = []
    b0_list: list[np.ndarray] = []

    for iu in range(u_breaks.size - 1):
        u0, u1 = float(u_breaks[iu]), float(u_breaks[iu + 1])
        half_u = 0.5 * (u1 - u0)
        mid_u = 0.5 * (u0 + u1)
        for iv in range(v_breaks.size - 1):
            v0, v1 = float(v_breaks[iv]), float(v_breaks[iv + 1])
            half_v = 0.5 * (v1 - v0)
            mid_v = 0.5 * (v0 + v1)
            for ru_idx in range(quadrature_order):
                u_val = mid_u + half_u * float(roots[ru_idx])
                wu = half_u * float(weights[ru_idx])
                for rv_idx in range(quadrature_order):
                    v_val = mid_v + half_v * float(roots[rv_idx])
                    wv = half_v * float(weights[rv_idx])
                    r0, r10, r01, r20, r11, r02 = _full_nurbs_basis_and_derivatives(
                        surface, u_val, v_val
                    )
                    a1 = r10 @ flat_ctrl
                    a2 = r01 @ flat_ctrl
                    a11 = r20 @ flat_ctrl
                    a12 = r11 @ flat_ctrl
                    a22 = r02 @ flat_ctrl
                    cross = surface.normal_orientation * np.cross(a1, a2)
                    area = float(np.linalg.norm(cross))
                    if area <= 1.0e-12:
                        raise ValueError(
                            "Rest NURBS surface has degenerate tangent area at a quadrature point."
                        )
                    normal = cross / area
                    metric = np.array(
                        [
                            [float(np.dot(a1, a1)), float(np.dot(a1, a2))],
                            [float(np.dot(a1, a2)), float(np.dot(a2, a2))],
                        ],
                        dtype=np.float64,
                    )
                    det_m = metric[0, 0] * metric[1, 1] - metric[0, 1] * metric[1, 0]
                    if det_m <= 1.0e-24:
                        raise ValueError("Rest NURBS surface metric is singular.")
                    metric_inv = (
                        np.array(
                            [
                                [metric[1, 1], -metric[0, 1]],
                                [-metric[1, 0], metric[0, 0]],
                            ],
                            dtype=np.float64,
                        )
                        / det_m
                    )
                    curv = np.array(
                        [
                            [float(np.dot(a11, normal)), float(np.dot(a12, normal))],
                            [float(np.dot(a12, normal)), float(np.dot(a22, normal))],
                        ],
                        dtype=np.float64,
                    )
                    r_list.append(r0)
                    ru_list.append(r10)
                    rv_list.append(r01)
                    ruu_list.append(r20)
                    ruv_list.append(r11)
                    rvv_list.append(r02)
                    da_list.append(area * wu * wv)
                    a0_list.append(metric)
                    a0_inv_list.append(metric_inv)
                    b0_list.append(curv)

    return (
        np.stack(r_list, axis=0),
        np.stack(ru_list, axis=0),
        np.stack(rv_list, axis=0),
        np.stack(ruu_list, axis=0),
        np.stack(ruv_list, axis=0),
        np.stack(rvv_list, axis=0),
        np.asarray(da_list, dtype=np.float64),
        np.stack(a0_list, axis=0),
        np.stack(a0_inv_list, axis=0),
        np.stack(b0_list, axis=0),
    )


def _greville_interpolation_matrix(surface: NURBSSurfaceGeometry, /) -> np.ndarray:
    gu = _greville_abscissae(
        np.asarray(surface.knots_u, dtype=np.float64), surface.degree_u
    )
    gv = _greville_abscissae(
        np.asarray(surface.knots_v, dtype=np.float64), surface.degree_v
    )
    rows: list[np.ndarray] = []
    for u_val in gu:
        for v_val in gv:
            r0, _, _, _, _, _ = _full_nurbs_basis_and_derivatives(
                surface, float(u_val), float(v_val)
            )
            rows.append(r0)
    return np.stack(rows, axis=0)


@final
class IGAContactHistory(StrictModule, NonTrainableState):
    """Control-point velocity and acceleration history for Implicit Newmark IGA."""

    velocity: Array
    acceleration: Array

    def __init__(self, velocity: ArrayLike, acceleration: ArrayLike, /) -> None:
        vel = jnp.asarray(velocity, dtype=jnp.float64)
        acc = jnp.asarray(acceleration, dtype=jnp.float64)
        if vel.ndim != 3 or vel.shape[-1] != 3 or acc.shape != vel.shape:
            raise ValueError(
                "IGAContactHistory requires matching (n_u, n_v, 3) velocity and acceleration."
            )
        self.velocity = vel
        self.acceleration = acc


def _validate_iga_shell_scalars(
    thickness: ArrayLike,
    density: ArrayLike,
    membrane_stiffness: ArrayLike,
    bending_stiffness: ArrayLike,
    support_stiffness: ArrayLike,
    dirichlet_penalty: float,
    /,
) -> tuple[float, float, float, float, float, float]:
    h_val = float(np.asarray(thickness, dtype=np.float64))
    rho_val = float(np.asarray(density, dtype=np.float64))
    em_val = float(np.asarray(membrane_stiffness, dtype=np.float64))
    eb_val = float(np.asarray(bending_stiffness, dtype=np.float64))
    ks_val = float(np.asarray(support_stiffness, dtype=np.float64))
    pen_val = float(dirichlet_penalty)
    positive_ok = all(
        np.isfinite(v) and v > 0.0 for v in (h_val, rho_val, em_val, pen_val)
    )
    nonneg_ok = all(np.isfinite(v) and v >= 0.0 for v in (eb_val, ks_val))
    if not (positive_ok and nonneg_ok):
        raise ValueError("IGA shell physical parameters are invalid.")
    return h_val, rho_val, em_val, eb_val, ks_val, pen_val


def _validate_fixed_control_mask(
    fixed_control_mask: ArrayLike | None, nu: int, nv: int, /
) -> np.ndarray:
    if fixed_control_mask is None:
        return np.zeros((nu, nv, 3), dtype=np.bool_)
    raw_mask = np.asarray(fixed_control_mask, dtype=np.bool_)
    if raw_mask.shape == (nu, nv):
        return np.broadcast_to(raw_mask[..., None], (nu, nv, 3)).copy()
    if raw_mask.shape == (nu, nv, 3):
        return raw_mask.copy()
    raise ValueError(f"fixed_control_mask must have shape {(nu, nv)} or {(nu, nv, 3)}.")


@final
class ImplicitIGAContactPlan(StrictModule, NonTrainableState):
    """Structural Kirchhoff-Love / membrane-bending NURBS shell contact plan."""

    surface: NURBSSurfaceGeometry
    rest_control_points: Array
    thickness: Array
    density: Array
    membrane_stiffness: Array
    bending_stiffness: Array
    support_stiffness: Array
    fixed_control_mask: Array
    gravity: Array
    quadrature_basis: Array
    quadrature_du: Array
    quadrature_dv: Array
    quadrature_duu: Array
    quadrature_duv: Array
    quadrature_dvv: Array
    quadrature_weights: Array
    reference_metric: Array
    reference_metric_inverse: Array
    reference_curvature: Array
    control_mass: Array
    greville_basis: Array
    dirichlet_penalty: float = eqx.field(static=True)
    quadrature_order: int = eqx.field(static=True)
    body_id: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        surface: NURBSSurfaceGeometry,
        rest_control_points: ArrayLike,
        /,
        *,
        thickness: ArrayLike = 0.05,
        density: ArrayLike = 1000.0,
        membrane_stiffness: ArrayLike = 1.0e5,
        bending_stiffness: ArrayLike = 1.0e5,
        support_stiffness: ArrayLike = 0.0,
        fixed_control_mask: ArrayLike | None = None,
        gravity: ArrayLike | tuple[float, float, float] = (0.0, 0.0, 0.0),
        dirichlet_penalty: float = 1.0e8,
        quadrature_order: int | None = None,
        body_id: int = 0,
        plan_id: str | None = None,
    ) -> None:
        nu, nv = surface.control_shape
        rest = np.asarray(rest_control_points, dtype=np.float64)
        if rest.shape == (nu * nv, 3):
            rest = rest.reshape((nu, nv, 3))
        if rest.shape != (nu, nv, 3) or np.any(~np.isfinite(rest)):
            raise ValueError(
                f"rest_control_points must be finite with shape {(nu, nv, 3)}."
            )
        h_val, rho_val, em_val, eb_val, ks_val, pen_val = _validate_iga_shell_scalars(
            thickness,
            density,
            membrane_stiffness,
            bending_stiffness,
            support_stiffness,
            dirichlet_penalty,
        )
        grav = np.asarray(gravity, dtype=np.float64)
        if grav.shape != (3,) or np.any(~np.isfinite(grav)):
            raise ValueError("gravity must be one finite 3-vector.")
        fixed_mask = _validate_fixed_control_mask(fixed_control_mask, nu, nv)
        q_order = (
            max(surface.degree_u, surface.degree_v) + 1
            if quadrature_order is None
            else int(quadrature_order)
        )
        if q_order < 1:
            raise ValueError("quadrature_order must be positive.")
        (
            r_mat,
            ru_mat,
            rv_mat,
            ruu_mat,
            ruv_mat,
            rvv_mat,
            da_vec,
            a0_mat,
            a0_inv_mat,
            b0_mat,
        ) = _nurbs_quadrature_tables(surface, rest, q_order)
        mass = r_mat.T @ ((rho_val * h_val * da_vec)[:, None] * r_mat)
        mass = 0.5 * (mass + mass.T)
        if np.any(np.linalg.eigvalsh(mass) <= 0.0):
            raise ValueError(
                "IGA consistent control-point mass matrix must be positive definite."
            )
        greville = _greville_interpolation_matrix(surface)
        body = int(body_id)
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "implicit-iga-contact-plan",
                    "surface": surface.surface_id,
                    "rest": array_tree_fingerprint(rest),
                    "thickness": float(h_val).hex(),
                    "density": float(rho_val).hex(),
                    "membrane": float(em_val).hex(),
                    "bending": float(eb_val).hex(),
                    "support": float(ks_val).hex(),
                    "fixed": array_tree_fingerprint(fixed_mask),
                    "gravity": array_tree_fingerprint(grav),
                    "quadrature_order": q_order,
                    "body_id": body,
                }
            )
            if plan_id is None
            else str(plan_id)
        )
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.surface = surface
        self.rest_control_points = jnp.asarray(rest, dtype=jnp.float64)
        self.thickness = jnp.asarray(h_val, dtype=jnp.float64)
        self.density = jnp.asarray(rho_val, dtype=jnp.float64)
        self.membrane_stiffness = jnp.asarray(em_val, dtype=jnp.float64)
        self.bending_stiffness = jnp.asarray(eb_val, dtype=jnp.float64)
        self.support_stiffness = jnp.asarray(ks_val, dtype=jnp.float64)
        self.fixed_control_mask = jnp.asarray(fixed_mask, dtype=jnp.bool_)
        self.gravity = jnp.asarray(grav, dtype=jnp.float64)
        self.quadrature_basis = jnp.asarray(r_mat, dtype=jnp.float64)
        self.quadrature_du = jnp.asarray(ru_mat, dtype=jnp.float64)
        self.quadrature_dv = jnp.asarray(rv_mat, dtype=jnp.float64)
        self.quadrature_duu = jnp.asarray(ruu_mat, dtype=jnp.float64)
        self.quadrature_duv = jnp.asarray(ruv_mat, dtype=jnp.float64)
        self.quadrature_dvv = jnp.asarray(rvv_mat, dtype=jnp.float64)
        self.quadrature_weights = jnp.asarray(da_vec, dtype=jnp.float64)
        self.reference_metric = jnp.asarray(a0_mat, dtype=jnp.float64)
        self.reference_metric_inverse = jnp.asarray(a0_inv_mat, dtype=jnp.float64)
        self.reference_curvature = jnp.asarray(b0_mat, dtype=jnp.float64)
        self.control_mass = jnp.asarray(mass, dtype=jnp.float64)
        self.greville_basis = jnp.asarray(greville, dtype=jnp.float64)
        self.dirichlet_penalty = pen_val
        self.quadrature_order = q_order
        self.body_id = body
        self.plan_id = identifier

    def prepare(
        self,
        /,
        *,
        method: ImplicitNewmarkMethod | None = None,
        precision: ContactPrecisionPolicy | None = None,
    ) -> ImplicitIGAContactParticipant:
        return prepare_implicit_iga_contact_participant(
            self, method=method, precision=precision
        )


@final
class _IGAGrevilleMap(StrictModule, NonTrainableState):
    basis: Array

    def __call__(self, displacement: Array, /) -> Array:
        flat = displacement.reshape((-1, 3))
        return contract("vc,cd->vd", self.basis.astype(flat.dtype), flat)


@final
class _IGAGrevilleTranspose(StrictModule, NonTrainableState):
    basis: Array
    shape: tuple[int, int, int] = eqx.field(static=True)

    def __call__(self, effort: Array, /) -> Array:
        pulled = contract("vc,vd->cd", self.basis.astype(effort.dtype), effort)
        return pulled.reshape(self.shape)


@final
class ImplicitIGAContactParticipant(AbstractImplicitContactParticipant):
    """Monolithic implicit IGA NURBS participant for FEM/MPM/Rigid/ABD coupling."""

    plan: ImplicitIGAContactPlan
    newmark: ImplicitNewmarkMethod
    geometry: LinearContactParticipant
    _participant_id: str = eqx.field(static=True)

    @property
    def participant_id(self) -> str:
        return self._participant_id

    @property
    def dof_space(self) -> ArraySpace:
        space = self.geometry.source_space
        if not isinstance(space, ArraySpace):
            raise TypeError("IGA control DOFs require ArraySpace.")
        return space

    @property
    def has_potential(self) -> bool:
        return True

    @property
    def surface(self) -> NURBSSurfaceGeometry:
        return self.plan.surface

    @property
    def rest_control_points(self) -> Array:
        return self.plan.rest_control_points

    def current_control_points(self, displacement: ArrayLike, /) -> Array:
        disp = self.dof_space.validate(
            jnp.asarray(displacement, dtype=self.rest_control_points.dtype)
        )
        return self.plan.rest_control_points + disp

    def _history(self, history: PyTree[Array], /) -> IGAContactHistory:
        if not isinstance(history, IGAContactHistory):
            raise TypeError("ImplicitIGAContactParticipant requires IGAContactHistory.")
        self.dof_space.validate(history.velocity)
        self.dof_space.validate(history.acceleration)
        return history

    def _surface_area_elements(self, displacement: Array, /) -> Array:
        controls = (self.plan.rest_control_points + displacement).reshape((-1, 3))
        a1 = contract("qc,cd->qd", self.plan.quadrature_du, controls)
        a2 = contract("qc,cd->qd", self.plan.quadrature_dv, controls)
        cross = jnp.cross(a1, a2)
        area_sq = jnp.sum(cross * cross, axis=-1)
        zero = jnp.zeros_like(area_sq)
        pos = area_sq > zero
        return jnp.where(
            pos, jnp.sqrt(jnp.where(pos, area_sq, jnp.ones_like(area_sq))), zero
        )

    def potential(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        del time, args
        disp = self.dof_space.validate(state)
        dtype = disp.dtype
        flat_disp = disp.reshape((-1, 3))
        controls = self.plan.rest_control_points.reshape((-1, 3)) + flat_disp
        a1 = contract("qc,cd->qd", self.plan.quadrature_du, controls)
        a2 = contract("qc,cd->qd", self.plan.quadrature_dv, controls)
        a11 = contract("qc,cd->qd", self.plan.quadrature_duu, controls)
        a12 = contract("qc,cd->qd", self.plan.quadrature_duv, controls)
        a22 = contract("qc,cd->qd", self.plan.quadrature_dvv, controls)

        g11 = jnp.sum(a1 * a1, axis=-1)
        g12 = jnp.sum(a1 * a2, axis=-1)
        g22 = jnp.sum(a2 * a2, axis=-1)
        metric = jnp.stack(
            (jnp.stack((g11, g12), axis=-1), jnp.stack((g12, g22), axis=-1)),
            axis=-2,
        )
        eps = 0.5 * (metric - self.plan.reference_metric)
        a0_inv = self.plan.reference_metric_inverse
        eps_mixed = contract("qij,qjk->qik", a0_inv, eps)
        membrane_density = jnp.sum(
            eps_mixed * jnp.swapaxes(eps_mixed, -1, -2), axis=(-2, -1)
        )
        energy = (
            0.5
            * self.plan.membrane_stiffness
            * self.plan.thickness
            * jnp.sum(self.plan.quadrature_weights * membrane_density)
        )

        cross = jnp.asarray(
            self.plan.surface.normal_orientation, dtype=dtype
        ) * jnp.cross(a1, a2)
        area = jnp.sqrt(jnp.maximum(jnp.sum(cross * cross, axis=-1), 1.0e-30))
        normal = cross / area[:, None]
        b11 = jnp.sum(a11 * normal, axis=-1)
        b12 = jnp.sum(a12 * normal, axis=-1)
        b22 = jnp.sum(a22 * normal, axis=-1)
        curv = jnp.stack(
            (jnp.stack((b11, b12), axis=-1), jnp.stack((b12, b22), axis=-1)),
            axis=-2,
        )
        kappa = curv - self.plan.reference_curvature
        kappa_mixed = contract("qij,qjk->qik", a0_inv, kappa)
        bending_density = jnp.sum(
            kappa_mixed * jnp.swapaxes(kappa_mixed, -1, -2), axis=(-2, -1)
        )
        energy = energy + (
            0.5
            * self.plan.bending_stiffness
            * (self.plan.thickness**3 / 12.0)
            * jnp.sum(self.plan.quadrature_weights * bending_density)
        )

        surface_disp = contract("qc,cd->qd", self.plan.quadrature_basis, flat_disp)
        energy = energy + 0.5 * self.plan.support_stiffness * jnp.sum(
            self.plan.quadrature_weights * jnp.sum(surface_disp * surface_disp, axis=-1)
        )

        lumped_mass = jnp.sum(self.plan.control_mass, axis=-1)
        energy = energy - jnp.sum(
            lumped_mass[:, None] * self.plan.gravity[None, :] * flat_disp
        )
        energy = energy + 0.5 * jnp.asarray(
            self.plan.dirichlet_penalty, dtype=dtype
        ) * jnp.sum(jnp.where(self.plan.fixed_control_mask, disp * disp, 0.0))

        if step_size is not None:
            history = self._history(committed_history)
            predictor = (
                self.dof_space.validate(accepted_state)
                + step_size * history.velocity
                + step_size**2 * (0.5 - self.newmark.beta) * history.acceleration
            )
            delta = (disp - predictor).reshape((-1, 3))
            energy = energy + jnp.sum(delta * (self.plan.control_mass @ delta)) / (
                2.0 * self.newmark.beta * step_size**2
            )
        return energy

    def evaluate(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantEvaluation:
        disp = self.dof_space.validate(state)
        history = self._history(committed_history)
        energy, residual = jax.value_and_grad(self.potential)(
            disp, history, accepted_state, time, step_size, args
        )
        areas = self._surface_area_elements(disp)
        min_area = jnp.min(areas)
        finite = (
            jnp.isfinite(energy)
            & jnp.all(jnp.isfinite(residual))
            & jnp.all(jnp.isfinite(areas))
        )
        admissible = finite & (min_area > 1.0e-12)
        trial = history
        if step_size is not None:
            predictor = (
                self.dof_space.validate(accepted_state)
                + step_size * history.velocity
                + step_size**2 * (0.5 - self.newmark.beta) * history.acceleration
            )
            acceleration = (disp - predictor) / (self.newmark.beta * step_size**2)
            velocity = history.velocity + step_size * (
                (1.0 - self.newmark.gamma) * history.acceleration
                + self.newmark.gamma * acceleration
            )
            trial = IGAContactHistory(velocity, acceleration)
            admissible = admissible & jnp.isfinite(step_size) & (step_size > 0.0)
        return ContactParticipantEvaluation(
            residual,
            trial,
            energy,
            admissible,
            admissible,
            admissible,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.zeros((), dtype=disp.dtype),
            jnp.asarray(jnp.inf, dtype=disp.dtype),
            jnp.where(admissible, jnp.int32(0), jnp.int32(1)),
            {"minimum_surface_jacobian": min_area},
        )

    def residual_jvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        disp = self.dof_space.validate(state)
        tangent = self.dof_space.validate(direction)
        return jax.jvp(
            lambda q: jax.grad(self.potential)(
                q, committed_history, accepted_state, time, step_size, args
            ),
            (disp,),
            (tangent,),
        )[1]

    def potential_hvp(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> Array:
        return self.residual_jvp(
            state, direction, committed_history, accepted_state, time, step_size, args
        )

    def step_limit(
        self,
        state: PyTree[Array],
        direction: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array | None,
        args: Any,
        /,
    ) -> ContactParticipantStepLimit:
        del accepted_state, time, step_size, args
        disp = self.dof_space.validate(state)
        delta = self.dof_space.validate(direction)
        dtype = disp.dtype
        zero = jnp.zeros((), dtype=dtype)
        one = jnp.ones((), dtype=dtype)
        finite = jnp.all(jnp.isfinite(disp)) & jnp.all(jnp.isfinite(delta))

        # ||a1(s) x a2(s)||^2 is a degree-4 polynomial p(s) = sum_{k=0}^4 p_k s^k
        # at every quadrature point; use its exact Bernstein convex-hull enclosure.
        ctrl0 = (self.plan.rest_control_points + disp).reshape((-1, 3))
        dctrl = delta.reshape((-1, 3))
        a1_0 = contract("qc,cd->qd", self.plan.quadrature_du, ctrl0)
        a2_0 = contract("qc,cd->qd", self.plan.quadrature_dv, ctrl0)
        da1 = contract("qc,cd->qd", self.plan.quadrature_du, dctrl)
        da2 = contract("qc,cd->qd", self.plan.quadrature_dv, dctrl)
        c0 = jnp.cross(a1_0, a2_0)
        c1 = jnp.cross(a1_0, da2) + jnp.cross(da1, a2_0)
        c2 = jnp.cross(da1, da2)
        p0 = jnp.sum(c0 * c0, axis=-1)
        p1 = 2.0 * jnp.sum(c0 * c1, axis=-1)
        p2 = jnp.sum(c1 * c1, axis=-1) + 2.0 * jnp.sum(c0 * c2, axis=-1)
        p3 = 2.0 * jnp.sum(c1 * c2, axis=-1)
        p4 = jnp.sum(c2 * c2, axis=-1)
        min_area0_sq = jnp.min(p0)
        pos0 = min_area0_sq > zero
        min_area0 = jnp.where(pos0, jnp.sqrt(jnp.where(pos0, min_area0_sq, one)), zero)
        eps_sq = jnp.asarray(1.0e-24, dtype=dtype)
        start_ok = jnp.all(p0 > eps_sq)

        quarter = jnp.asarray(0.25, dtype=dtype)
        half = jnp.asarray(0.5, dtype=dtype)
        sixth = jnp.asarray(1.0 / 6.0, dtype=dtype)
        three_quarters = jnp.asarray(0.75, dtype=dtype)

        def interval_safe(a: Array, b: Array) -> Array:
            h = b - a
            q0 = p0 + a * (p1 + a * (p2 + a * (p3 + a * p4)))
            q1 = h * (p1 + a * (2.0 * p2 + a * (3.0 * p3 + 4.0 * a * p4)))
            q2 = (h * h) * (p2 + a * (3.0 * p3 + 6.0 * a * p4))
            q3 = (h * h * h) * (p3 + 4.0 * a * p4)
            q4 = (h * h * h * h) * p4
            b0 = q0
            b1 = q0 + quarter * q1
            b2 = q0 + half * q1 + sixth * q2
            b3 = q0 + three_quarters * q1 + half * q2 + quarter * q3
            b4 = q0 + q1 + q2 + q3 + q4
            min_bern = jnp.minimum(
                jnp.minimum(jnp.minimum(b0, b1), jnp.minimum(b2, b3)), b4
            )
            return jnp.all(min_bern > eps_sq)

        def march_body(_: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            t_safe, width = carry
            cand = jnp.minimum(t_safe + width, one)
            ok = interval_safe(t_safe, cand)
            next_t = jnp.where(ok, cand, t_safe)
            next_w = jnp.where(ok, jnp.minimum(2.0 * width, one - next_t), 0.5 * width)
            return next_t, next_w

        step, _ = jax.lax.fori_loop(0, 32, march_body, (zero, one))
        valid = finite & start_ok
        guarantee = ContactGuaranteeEvidence(
            ContactGuaranteeLevel.ENCLOSURE_CONSERVATIVE,
            finite=finite,
            work_complete=valid,
            failure_code=jnp.where(valid, jnp.int32(0), jnp.int32(1)),
            margin=min_area0,
            backend_id=self.plan.plan_id,
        )
        return ContactParticipantStepLimit(
            jnp.where(valid, step, zero),
            valid,
            valid,
            guarantee,
            jnp.where(valid, jnp.int32(0), jnp.int32(1)),
            jnp.asarray(-1, dtype=jnp.int32),
            self.participant_id,
        )

    def contact_velocity(
        self,
        state: PyTree[Array],
        committed_history: PyTree[Array],
        accepted_state: PyTree[Array],
        time: Array,
        step_size: Array,
        args: Any,
        /,
    ) -> Array:
        del time, args
        history = self._history(committed_history)
        predictor = (
            self.dof_space.validate(accepted_state)
            + step_size * history.velocity
            + step_size**2 * (0.5 - self.newmark.beta) * history.acceleration
        )
        acceleration = (self.dof_space.validate(state) - predictor) / (
            self.newmark.beta * step_size**2
        )
        return history.velocity + step_size * (
            (1.0 - self.newmark.gamma) * history.acceleration
            + self.newmark.gamma * acceleration
        )

    def contact_velocity_scale(self, step_size: Array, /) -> Array:
        return self.newmark.position_to_velocity_scale(step_size, step_size.dtype)


@checked
def prepare_implicit_iga_contact_participant(
    plan: ImplicitIGAContactPlan,
    /,
    *,
    method: ImplicitNewmarkMethod | None = None,
    precision: ContactPrecisionPolicy | None = None,
) -> ImplicitIGAContactParticipant:
    """Prepare one ImplicitIGAContactParticipant with exact Greville kinematics."""
    nu, nv = plan.surface.control_shape
    n_ctrl = nu * nv
    topology = CollisionSurfacePlan(
        np.arange(n_ctrl, dtype=np.int64),
        ambient_dimension=3,
        body_ids=plan.body_id,
        participant_ids=plan.body_id,
        allow_isolated_vertices=True,
    )
    shape = (nu, nv, 3)
    dtype = plan.rest_control_points.dtype
    source = ArraySpace(shape, dtype=dtype)
    action = _IGAGrevilleMap(plan.greville_basis)
    transpose = _IGAGrevilleTranspose(plan.greville_basis, shape)
    reference = action(plan.rest_control_points)
    operator = FunctionLinearOperator(
        action,
        source=source,
        target=ArraySpace(reference.shape, dtype=dtype),
        transpose_action=transpose,
        operator_id=f"{plan.plan_id}:greville-surface-map",
    )
    surface = PreparedCollisionSurface(topology, reference, operator, precision=precision)
    return ImplicitIGAContactParticipant(
        plan,
        ImplicitNewmarkMethod() if method is None else method,
        LinearContactParticipant(surface),
        f"{plan.plan_id}:iga-mechanics",
    )


def _validate_binding_controls(
    surface: NURBSSurfaceGeometry,
    iga_participant_index: int | None,
    fixed_control_points: ArrayLike | None,
    /,
) -> tuple[int | None, Array | None]:
    if (iga_participant_index is None) == (fixed_control_points is None):
        raise ValueError(
            "Supply exactly one of iga_participant_index or fixed_control_points."
        )
    iga_idx = None if iga_participant_index is None else int(iga_participant_index)
    if iga_idx is not None and iga_idx < 0:
        raise ValueError("iga_participant_index must be nonnegative.")
    if fixed_control_points is None:
        return iga_idx, None
    host_ctrl = np.asarray(fixed_control_points, dtype=np.float64)
    nu, nv = surface.control_shape
    if host_ctrl.shape == (nu * nv, 3):
        host_ctrl = host_ctrl.reshape((nu, nv, 3))
    if host_ctrl.shape != (nu, nv, 3) or np.any(~np.isfinite(host_ctrl)):
        raise ValueError("fixed_control_points must be finite (n_u, n_v, 3).")
    return None, jnp.asarray(host_ctrl, dtype=jnp.float64)


def _validate_binding_vertices(
    query_vertex_indices: Sequence[int] | ArrayLike | None, /
) -> Array | None:
    if query_vertex_indices is None:
        return None
    verts = np.asarray(query_vertex_indices, dtype=np.int32)
    if verts.ndim != 1 or verts.size == 0 or np.any(verts < 0):
        raise ValueError("query_vertex_indices must be nonempty nonnegative ints.")
    return jnp.asarray(verts, dtype=jnp.int32)


@final
class DirectNURBSContactBinding(StrictModule, NonTrainableState):
    """Exact proxy-free Point-NURBS contact coupling inside MonolithicContactPlan."""

    surface: NURBSSurfaceGeometry
    query_geometry_index: int = eqx.field(static=True)
    iga_participant_index: int | None = eqx.field(static=True)
    fixed_control_points: Array | None
    query_vertex_indices: Array | None
    activation_distance: float = eqx.field(static=True)
    stiffness: Array
    minimum_separation: float = eqx.field(static=True)
    friction_coefficient: Array | None
    velocity_threshold: float = eqx.field(static=True)
    binding_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        surface: NURBSSurfaceGeometry,
        query_geometry_index: int,
        /,
        *,
        iga_participant_index: int | None = None,
        fixed_control_points: ArrayLike | None = None,
        query_vertex_indices: Sequence[int] | ArrayLike | None = None,
        activation_distance: float,
        stiffness: ArrayLike,
        minimum_separation: float = 0.0,
        friction_coefficient: ArrayLike | None = None,
        velocity_threshold: float = 1.0e-3,
    ) -> None:
        q_idx = int(query_geometry_index)
        if q_idx < 0:
            raise ValueError("query_geometry_index must be nonnegative.")
        iga_idx, fixed_ctrl = _validate_binding_controls(
            surface, iga_participant_index, fixed_control_points
        )
        q_verts = _validate_binding_vertices(query_vertex_indices)
        d_hat = float(activation_distance)
        min_sep = float(minimum_separation)
        eps_v = float(velocity_threshold)
        stiff = jnp.asarray(stiffness, dtype=jnp.float64)
        if (
            not np.isfinite(d_hat)
            or d_hat <= 0.0
            or not np.isfinite(min_sep)
            or min_sep < 0.0
            or not np.isfinite(eps_v)
            or eps_v <= 0.0
            or stiff.shape != ()
            or not bool(jnp.isfinite(stiff))
            or float(stiff) <= 0.0
        ):
            raise ValueError("DirectNURBSContactBinding barrier parameters are invalid.")
        mu_arr: Array | None = None
        if friction_coefficient is not None:
            mu_arr = jnp.asarray(friction_coefficient, dtype=jnp.float64)
            if (
                mu_arr.shape != ()
                or not bool(jnp.isfinite(mu_arr))
                or float(mu_arr) < 0.0
            ):
                raise ValueError(
                    "friction_coefficient must be a finite nonnegative scalar."
                )
        self.surface = surface
        self.query_geometry_index = q_idx
        self.iga_participant_index = iga_idx
        self.fixed_control_points = fixed_ctrl
        self.query_vertex_indices = q_verts
        self.activation_distance = d_hat
        self.stiffness = stiff
        self.minimum_separation = min_sep
        self.friction_coefficient = mu_arr
        self.velocity_threshold = eps_v
        self.binding_id = canonical_fingerprint(
            {
                "kind": "direct-nurbs-contact-binding",
                "surface": surface.surface_id,
                "query_geometry_index": q_idx,
                "iga_participant_index": iga_idx,
                "fixed_control_points": None
                if fixed_ctrl is None
                else array_tree_fingerprint(np.asarray(fixed_ctrl)),
                "query_vertex_indices": None
                if q_verts is None
                else array_tree_fingerprint(np.asarray(q_verts)),
                "activation_distance": d_hat.hex(),
                "stiffness": float(stiff).hex(),
                "minimum_separation": min_sep.hex(),
                "friction_coefficient": None if mu_arr is None else float(mu_arr).hex(),
                "velocity_threshold": eps_v.hex(),
            }
        )


@final
class DirectNURBSContactEvaluation(StrictModule):
    """Direct exact Point-NURBS barrier and friction evaluation."""

    energy: Array
    query_force: Array
    control_force: Array
    friction_query_force: Array
    friction_control_force: Array
    minimum_gap: Array
    active_contacts: Array
    action_reaction_residual: Array
    finite: Array
    successful: Array


def _direct_nurbs_barrier_energy_and_projections(
    binding: DirectNURBSContactBinding,
    active_pts: Array,
    ctrl: Array,
    /,
) -> tuple[Array, PointNURBSProjection]:
    """Compute direct Point-NURBS barrier energy and projections in a single pass."""
    dtype = active_pts.dtype
    d_hat = jnp.asarray(binding.activation_distance, dtype=dtype)
    min_sep = jnp.asarray(binding.minimum_separation, dtype=dtype)
    stiff = binding.stiffness.astype(dtype)
    act_sq = (min_sep + d_hat) ** 2
    tiny = jnp.finfo(dtype).tiny
    projs = jax.vmap(lambda pt: project_point_onto_nurbs(binding.surface, ctrl, pt))(
        active_pts
    )
    d2 = projs.distance_squared
    active = projs.converged & (d2 < act_sq)
    safe_d2 = jnp.where(active, jnp.maximum(d2, min_sep * min_sep + tiny), act_sq)
    val = physical_clamped_log_barrier(safe_d2, d_hat, min_sep)
    val = jnp.where(projs.converged & (d2 <= min_sep * min_sep), jnp.inf, val)
    energy = stiff * jnp.sum(jnp.where(active, val, jnp.zeros_like(val)))
    return energy, projs


def _direct_nurbs_contact_energy(
    binding: DirectNURBSContactBinding,
    query_positions: ArrayLike,
    control_points: ArrayLike,
    /,
) -> Array:
    """Evaluate only the scalar barrier energy without computing contact force gradients."""
    q_pos = jnp.asarray(query_positions)
    ctrl = jnp.asarray(control_points, dtype=q_pos.dtype)
    selected_idx = (
        jnp.arange(q_pos.shape[0], dtype=jnp.int32)
        if binding.query_vertex_indices is None
        else binding.query_vertex_indices
    )
    energy, _ = _direct_nurbs_barrier_energy_and_projections(
        binding, q_pos[selected_idx], ctrl
    )
    return energy


@checked
def evaluate_direct_nurbs_contact(
    binding: DirectNURBSContactBinding,
    query_positions: ArrayLike,
    control_points: ArrayLike,
    /,
    *,
    query_velocities: ArrayLike | None = None,
    control_velocities: ArrayLike | None = None,
    friction_coefficient: ArrayLike | None = None,
) -> DirectNURBSContactEvaluation:
    """Evaluate exact barrier potential and action-reaction forces on a NURBS surface."""
    q_pos = jnp.asarray(query_positions)
    dtype = q_pos.dtype
    ctrl = jnp.asarray(control_points, dtype=dtype)
    if q_pos.ndim != 2 or q_pos.shape[1] != 3:
        raise ValueError("query_positions must have shape (V, 3).")
    nu, nv = binding.surface.control_shape
    if ctrl.shape != (nu, nv, 3):
        raise ValueError(f"control_points must have shape {(nu, nv, 3)}.")
    selected_idx = (
        jnp.arange(q_pos.shape[0], dtype=jnp.int32)
        if binding.query_vertex_indices is None
        else binding.query_vertex_indices
    )
    active_pts = q_pos[selected_idx]
    d_hat = jnp.asarray(binding.activation_distance, dtype=dtype)
    min_sep = jnp.asarray(binding.minimum_separation, dtype=dtype)
    stiff = binding.stiffness.astype(dtype)
    act_sq = (min_sep + d_hat) ** 2
    tiny = jnp.finfo(dtype).tiny

    (energy, projs), (grad_pts, grad_ctrl) = jax.value_and_grad(
        lambda pts, q_ctrl: _direct_nurbs_barrier_energy_and_projections(
            binding, pts, q_ctrl
        ),
        argnums=(0, 1),
        has_aux=True,
    )(active_pts, ctrl)
    query_force = jnp.zeros_like(q_pos).at[selected_idx].add(-grad_pts)
    control_force = -grad_ctrl

    d2 = projs.distance_squared
    gaps = projs.distance - min_sep
    active = projs.converged & (d2 < act_sq)
    min_gap = jnp.min(jnp.where(projs.converged, gaps, -jnp.inf), initial=jnp.inf)
    active_count = jnp.sum(active, dtype=jnp.int32)

    fric_q_force = jnp.zeros_like(q_pos)
    fric_c_force = jnp.zeros_like(ctrl)
    mu_val = (
        binding.friction_coefficient
        if friction_coefficient is None
        else jnp.asarray(friction_coefficient, dtype=dtype)
    )
    if mu_val is not None and query_velocities is not None:
        q_vel = jnp.asarray(query_velocities, dtype=dtype)
        c_vel = (
            jnp.zeros_like(ctrl)
            if control_velocities is None
            else jnp.asarray(control_velocities, dtype=dtype)
        )
        active_vel = q_vel[selected_idx]
        eps_v = jnp.asarray(binding.velocity_threshold, dtype=dtype)
        safe_d2 = jnp.where(active, jnp.maximum(d2, min_sep * min_sep + tiny), act_sq)
        safe_dist = jnp.sqrt(jnp.maximum(safe_d2, tiny))
        shifted = jnp.maximum(safe_d2 - min_sep * min_sep, tiny)
        thresh = (2.0 * min_sep + d_hat) * d_hat
        b_prime = clamped_log_barrier_first_derivative(shifted, thresh)
        lambda_n = jnp.where(
            active,
            jnp.maximum(
                -stiff
                * physical_barrier_scale(d_hat, min_sep)
                * b_prime
                * 2.0
                * safe_dist,
                0.0,
            ),
            0.0,
        )
        # Use actual contact separation normal (handles boundary-clamped edge/corner contacts).
        disp_sq = jnp.sum(projs.displacement * projs.displacement, axis=-1)
        has_disp = disp_sq > tiny
        safe_disp_norm = jnp.sqrt(jnp.where(has_disp, disp_sq, jnp.ones_like(disp_sq)))
        contact_normals = jnp.where(
            has_disp[:, None],
            projs.displacement / safe_disp_norm[:, None],
            projs.normal,
        )
        su = binding.surface.degree_u + 1
        sv = binding.surface.degree_v + 1
        zero_i32 = jnp.asarray(0, dtype=jnp.int32)

        def point_friction(
            v_p: Array,
            lam: Array,
            normal: Array,
            basis: Array,
            span_u: Array,
            span_v: Array,
        ) -> tuple[Array, Array]:
            i0 = span_u - binding.surface.degree_u
            j0 = span_v - binding.surface.degree_v
            local_v = jax.lax.dynamic_slice(c_vel, (i0, j0, zero_i32), (su, sv, 3))
            v_surf = contract("ab,abd->d", basis, local_v)
            v_rel = v_p - v_surf
            v_tan = v_rel - jnp.dot(v_rel, normal) * normal
            f_rel = -(mu_val.astype(dtype) * lam) * smooth_coulomb_tangent_direction(
                v_tan, eps_v
            )
            local_ctrl_f = -basis[..., None] * f_rel[None, None, :]
            full_ctrl_f = jax.lax.dynamic_update_slice(
                jnp.zeros_like(ctrl), local_ctrl_f, (i0, j0, zero_i32)
            )
            return f_rel, full_ctrl_f

        f_pts, f_ctrls = jax.vmap(point_friction)(
            active_vel,
            lambda_n,
            contact_normals,
            projs.evaluation.basis,
            projs.evaluation.span_u,
            projs.evaluation.span_v,
        )
        fric_q_force = fric_q_force.at[selected_idx].add(f_pts)
        fric_c_force = jnp.sum(f_ctrls, axis=0)

    total_net = jnp.sum(query_force, axis=0) + jnp.sum(control_force, axis=(0, 1))
    action_reaction = jnp.linalg.norm(total_net)
    finite = (
        jnp.isfinite(energy)
        & jnp.all(jnp.isfinite(query_force))
        & jnp.all(jnp.isfinite(control_force))
        & jnp.all(jnp.isfinite(fric_q_force))
        & jnp.all(jnp.isfinite(fric_c_force))
        & jnp.isfinite(min_gap)
    )
    successful = finite & jnp.all(projs.converged) & (min_gap > 0.0)
    return DirectNURBSContactEvaluation(
        energy=energy,
        query_force=query_force,
        control_force=control_force,
        friction_query_force=fric_q_force,
        friction_control_force=fric_c_force,
        minimum_gap=min_gap,
        active_contacts=active_count,
        action_reaction_residual=action_reaction,
        finite=finite,
        successful=successful,
    )


@checked
def direct_nurbs_contact_step_limit(
    binding: DirectNURBSContactBinding,
    start_query_positions: ArrayLike,
    end_query_positions: ArrayLike,
    start_control_points: ArrayLike,
    end_control_points: ArrayLike,
    /,
) -> tuple[Array, Array]:
    """Conservative convex-hull ACCD step limit over all query vertices vs NURBS."""
    p0 = jnp.asarray(start_query_positions)
    dtype = p0.dtype
    p1 = jnp.asarray(end_query_positions, dtype=dtype)
    q0 = jnp.asarray(start_control_points, dtype=dtype)
    q1 = jnp.asarray(end_control_points, dtype=dtype)
    selected_idx = (
        jnp.arange(p0.shape[0], dtype=jnp.int32)
        if binding.query_vertex_indices is None
        else binding.query_vertex_indices
    )
    results = jax.vmap(
        lambda a, b: nurbs_convex_hull_accd(
            binding.surface,
            q0,
            q1,
            a,
            b,
            minimum_separation=binding.minimum_separation,
        )
    )(p0[selected_idx], p1[selected_idx])
    return jnp.min(results.time_of_impact), jnp.all(
        results.successful & results.conservative
    )


__all__ = [
    "DirectNURBSContactBinding",
    "DirectNURBSContactEvaluation",
    "IGAContactHistory",
    "ImplicitIGAContactParticipant",
    "ImplicitIGAContactPlan",
    "direct_nurbs_contact_step_limit",
    "evaluate_direct_nurbs_contact",
    "prepare_implicit_iga_contact_participant",
]
