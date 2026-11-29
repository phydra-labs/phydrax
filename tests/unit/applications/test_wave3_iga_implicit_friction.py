#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Wave 3 tests: direct Point-NURBS IGA contact, fully implicit friction,
axisymmetric/F-bar MPM, physical convergence norm, Eisenstat-Walker forcing,
and pressure-controlled ABD platens.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.contact import (
    AffineBodyHistory,
    AffineBodyPlan,
    axisymmetric_radial_metric_weights,
    AxisymmetricFBarMPMContactPlan,
    AxisymmetricFBarMPMHistory,
    ContactForcingStrategy,
    ContactParticipantEvaluation,
    ContactParticipantStepLimit,
    ContactSolvePolicy,
    DirectNURBSContactBinding,
    eisenstat_walker_forcing_term,
    evaluate_direct_nurbs_contact,
    f_bar_deformation_gradient,
    FrictionCouplingMode,
    grid_dof_inf_step_norm,
    IGAContactHistory,
    ImplicitIGAContactPlan,
    initialize_monolithic_contact_state,
    LaggedCoulombFrictionPlan,
    make_implicit_contact_participant,
    monolithic_contact_solution_jvp,
    monolithic_contact_solution_vjp,
    MonolithicContactPlan,
    particle_physical_step_norm,
    platen_normal_stress,
    prepare_monolithic_contact_equilibrium,
    prepare_monolithic_contact_step,
    PressureControlledABDPlatenPlan,
    smooth_coulomb_tangent_direction,
    solve_monolithic_contact_equilibrium,
    solve_monolithic_contact_step,
)
from phydrax.discretization.contact import (
    CollisionSurfacePlan,
    ContactGuaranteeEvidence,
    ContactGuaranteeLevel,
    ContactParticipantScene,
    evaluate_nurbs_surface,
    LinearContactParticipant,
    nurbs_convex_hull_accd,
    NURBSSurfaceGeometry,
    point_nurbs_distance_hessian,
    PreparedCollisionSurface,
    project_low_rank_psd,
    project_point_onto_nurbs,
    selection_collision_operator,
)


def _rational_cylinder_patch() -> tuple[NURBSSurfaceGeometry, Array]:
    """Exact rational quarter-cylinder of radius 1.0, height 1.0 (deg 2 x 3)."""
    ku = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    kv = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    w_u = np.asarray((1.0, np.sqrt(0.5), 1.0), dtype=np.float64)
    w_v = np.asarray((1.0, 1.15, 0.9, 1.0), dtype=np.float64)
    surface = NURBSSurfaceGeometry(
        ku, kv, degree_u=2, degree_v=3, weights=np.outer(w_u, w_v)
    )
    arc = np.asarray(((1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64)
    controls = np.zeros((3, 4, 3), dtype=np.float64)
    for i in range(3):
        for j in range(4):
            controls[i, j] = (arc[i, 0], arc[i, 1], float(j) / 3.0)
    return surface, jnp.asarray(controls, dtype=jnp.float64)


def _bicubic_rational_dome() -> tuple[NURBSSurfaceGeometry, Array]:
    """Smooth curved bicubic rational NURBS dome z(x, y) >= 0."""
    knots = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    weights = np.asarray(
        (
            (1.0, 1.1, 1.1, 1.0),
            (1.1, 1.35, 1.35, 1.1),
            (1.1, 1.35, 1.35, 1.1),
            (1.0, 1.1, 1.1, 1.0),
        ),
        dtype=np.float64,
    )
    surface = NURBSSurfaceGeometry(knots, knots, degree_u=3, degree_v=3, weights=weights)
    xs = np.linspace(-1.0, 1.0, 4, dtype=np.float64)
    ys = np.linspace(-1.0, 1.0, 4, dtype=np.float64)
    controls = np.zeros((4, 4, 3), dtype=np.float64)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            z = 0.45 * (1.0 - 0.35 * (x * x + y * y))
            controls[i, j] = (x, y, z)
    return surface, jnp.asarray(controls, dtype=jnp.float64)


@pytest.mark.strict_jax
def test_nurbs_surface_derivatives_and_closest_point_projection() -> None:
    cyl_surf, cyl_q = _rational_cylinder_patch()
    ev = evaluate_nurbs_surface(cyl_surf, cyl_q, 0.37, 0.61)
    assert bool(ev.valid)
    np.testing.assert_allclose(jnp.linalg.norm(ev.point[:2]), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(jnp.linalg.norm(ev.normal), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(jnp.dot(ev.normal, ev.du), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(jnp.dot(ev.normal, ev.dv), 0.0, atol=1.0e-14)

    def point_fn(uv: Array) -> Array:
        return evaluate_nurbs_surface(cyl_surf, cyl_q, uv[0], uv[1]).point

    uv0 = jnp.asarray((0.37, 0.61), dtype=jnp.float64)
    jac = jax.jacfwd(point_fn)(uv0)
    hess = jax.hessian(point_fn)(uv0)
    np.testing.assert_allclose(ev.du, jac[:, 0], atol=1.0e-13)
    np.testing.assert_allclose(ev.dv, jac[:, 1], atol=1.0e-13)
    np.testing.assert_allclose(ev.duu, hess[:, 0, 0], atol=1.0e-13)
    np.testing.assert_allclose(ev.duv, hess[:, 0, 1], atol=1.0e-13)
    np.testing.assert_allclose(ev.dvv, hess[:, 1, 1], atol=1.0e-13)

    # Exact closest-point projection onto rational cylinder (radius = 1, point at r = 1.25).
    angle = 0.62
    query = jnp.asarray(
        (1.25 * np.cos(angle), 1.25 * np.sin(angle), 0.43), dtype=jnp.float64
    )
    proj = project_point_onto_nurbs(cyl_surf, cyl_q, query)
    assert bool(proj.converged)
    np.testing.assert_allclose(proj.distance, 0.25, atol=1.0e-12)
    expected_pt = jnp.asarray((np.cos(angle), np.sin(angle), 0.43), dtype=jnp.float64)
    np.testing.assert_allclose(proj.surface_point, expected_pt, atol=1.0e-12)

    # Exact closest-point projection onto curved bicubic rational dome (interior + boundary).
    dome_surf, dome_q = _bicubic_rational_dome()
    true_uv = jnp.asarray((0.35, 0.68), dtype=jnp.float64)
    dome_ev = evaluate_nurbs_surface(dome_surf, dome_q, true_uv[0], true_uv[1])
    dome_query = dome_ev.point + 0.18 * dome_ev.normal
    dome_proj = project_point_onto_nurbs(dome_surf, dome_q, dome_query)
    assert bool(dome_proj.converged)
    np.testing.assert_allclose(dome_proj.uv, true_uv, atol=1.0e-12)
    np.testing.assert_allclose(dome_proj.distance, 0.18, atol=1.0e-12)

    # Boundary-clamped projection (outside u > 1 edge).
    edge_query = jnp.asarray((1.4, 0.15, 0.3), dtype=jnp.float64)
    edge_proj = project_point_onto_nurbs(dome_surf, dome_q, edge_query)
    assert bool(edge_proj.converged)
    assert bool(edge_proj.boundary_clamped[0])
    np.testing.assert_allclose(edge_proj.uv[0], 1.0, atol=1.0e-12)

    # Verify IFT derivative d(uv*)/d(x_p) matches finite differences.
    jac_uv = jax.jacfwd(
        lambda pt: (
            project_point_onto_nurbs(dome_surf, dome_q, pt, initial_uv=dome_proj.uv).uv
        )
    )(dome_query)
    eps = 1.0e-6
    fd_cols = []
    for axis in range(3):
        delta = jnp.zeros((3,), dtype=jnp.float64).at[axis].set(eps)
        uv_p = project_point_onto_nurbs(
            dome_surf, dome_q, dome_query + delta, initial_uv=dome_proj.uv
        ).uv
        uv_m = project_point_onto_nurbs(
            dome_surf, dome_q, dome_query - delta, initial_uv=dome_proj.uv
        ).uv
        fd_cols.append((uv_p - uv_m) / (2.0 * eps))
    fd_jac = jnp.stack(fd_cols, axis=1)
    np.testing.assert_allclose(jac_uv, fd_jac, rtol=1.0e-7, atol=1.0e-9)


@pytest.mark.strict_jax
def test_nurbs_schur_hessian_and_low_rank_psd_projection() -> None:
    dome_surf, dome_q = _bicubic_rational_dome()
    dome_ev = evaluate_nurbs_surface(dome_surf, dome_q, 0.42, 0.57)
    query = dome_ev.point + 0.16 * dome_ev.normal
    proj = project_point_onto_nurbs(dome_surf, dome_q, query)
    hess_res = point_nurbs_distance_hessian(dome_surf, dome_q, query, proj)
    assert bool(hess_res.valid)
    assert hess_res.subspace_basis.shape[1] == 5
    assert hess_res.subspace_hessian.shape == (5, 5)
    np.testing.assert_allclose(
        hess_res.subspace_basis @ hess_res.subspace_hessian @ hess_res.subspace_basis.T,
        hess_res.hessian,
        atol=1.0e-12,
    )

    # Compare Schur-complement Hessian against jax.hessian(d^2(z)) to < 1e-10!
    z0 = jnp.concatenate((query[None, :], dome_q.reshape((-1, 3))), axis=0).reshape((-1,))

    def dist_sq_fn(z: Array) -> Array:
        pts = z.reshape((-1, 3))
        return project_point_onto_nurbs(
            dome_surf, pts[1:], pts[0], initial_uv=proj.uv
        ).distance_squared

    grad_ad = jax.grad(dist_sq_fn)(z0)
    hess_ad = jax.hessian(dist_sq_fn)(z0)
    np.testing.assert_allclose(hess_res.gradient, grad_ad, atol=1.0e-12)
    np.testing.assert_allclose(hess_res.hessian, hess_ad, rtol=1.0e-10, atol=1.0e-10)

    # Low-rank <= 5x5 spectral PSD projection: concave side has negative eigenvalues.
    cyl_surf, cyl_q = _rational_cylinder_patch()
    inside_pt = jnp.asarray(
        (0.55 * np.cos(0.6), 0.55 * np.sin(0.6), 0.45), dtype=jnp.float64
    )
    h_in = point_nurbs_distance_hessian(cyl_surf, cyl_q, inside_pt)
    psd_in = project_low_rank_psd(h_in.subspace_basis, h_in.subspace_hessian)
    assert bool(psd_in.successful)
    assert float(jnp.min(psd_in.raw_eigenvalues)) < -1.0e-2
    assert float(jnp.min(psd_in.projected_eigenvalues)) >= 0.0
    full_eigs = np.linalg.eigvalsh(np.asarray(psd_in.projected_hessian))
    assert float(np.min(full_eigs)) >= -1.0e-12

    # Already-PSD convex point (point on surface e=0 -> H^z = 2 (w w^T) kron (n n^T) is exact PSD!).
    on_surf_pt = evaluate_nurbs_surface(dome_surf, dome_q, 0.42, 0.57).point
    h_convex = point_nurbs_distance_hessian(dome_surf, dome_q, on_surf_pt)
    psd_convex = project_low_rank_psd(h_convex.subspace_basis, h_convex.subspace_hessian)
    assert bool(psd_convex.successful)
    assert float(jnp.min(psd_convex.raw_eigenvalues)) >= -1.0e-12
    np.testing.assert_allclose(
        psd_convex.projected_hessian, h_convex.hessian, atol=1.0e-12
    )


@pytest.mark.strict_jax
def test_nurbs_convex_hull_accd_prevents_tunneling_and_admits_separated() -> None:
    cyl_surf, cyl_q = _rational_cylinder_patch()
    angle = 0.65
    p_start = jnp.asarray(
        (1.25 * np.cos(angle), 1.25 * np.sin(angle), 0.5), dtype=jnp.float64
    )
    p_penetrate = jnp.asarray(
        (0.55 * np.cos(angle), 0.55 * np.sin(angle), 0.5), dtype=jnp.float64
    )
    exact_toi = 0.25 / 0.70

    hit = nurbs_convex_hull_accd(cyl_surf, cyl_q, cyl_q, p_start, p_penetrate)
    assert bool(hit.successful)
    assert bool(hit.conservative)
    assert not bool(hit.separated)
    assert 0.0 < float(hit.time_of_impact) < exact_toi < 1.0
    # Verify point at t_toi strictly stays outside radius 1.0 (zero penetration!).
    p_at_toi = p_start + hit.time_of_impact * (p_penetrate - p_start)
    assert float(jnp.linalg.norm(p_at_toi[:2])) > 1.0

    # Separated trajectory stays strictly outside -> t_toi == 1.0.
    p_sep = jnp.asarray(
        (1.10 * np.cos(angle), 1.10 * np.sin(angle), 0.65), dtype=jnp.float64
    )
    sep = nurbs_convex_hull_accd(cyl_surf, cyl_q, cyl_q, p_start, p_sep)
    assert bool(sep.successful)
    assert bool(sep.separated)
    np.testing.assert_allclose(sep.time_of_impact, 1.0, atol=1.0e-15)

    # Moving NURBS dome advancing toward a point must also trigger conservative t_toi < 1.
    dome_surf, dome_q = _bicubic_rational_dome()
    dome_ev = evaluate_nurbs_surface(dome_surf, dome_q, 0.5, 0.5)
    p0 = dome_ev.point + 0.15 * dome_ev.normal
    dome_q_end = dome_q + 0.35 * dome_ev.normal[None, None, :]
    moving_hit = nurbs_convex_hull_accd(dome_surf, dome_q, dome_q_end, p0, p0)
    assert bool(moving_hit.successful)
    assert 0.0 < float(moving_hit.time_of_impact) < 1.0


def _particle_limit(
    q: Array,
    direction: Array,
    accepted: Array,
    time: Array,
    dt: Array | None,
    args: Any,
) -> ContactParticipantStepLimit:
    del direction, accepted, time, dt, args
    return ContactParticipantStepLimit(
        jnp.asarray(1.0, dtype=q.dtype),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
        ContactGuaranteeEvidence(
            ContactGuaranteeLevel.ANALYTIC_CONSERVATIVE,
            backend_id="particle-unrestricted",
        ),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
        "particle-point",
    )


def test_implicit_iga_contact_participant_monolithic_impact_zero_penetration() -> None:
    dome_surf, dome_q = _bicubic_rational_dome()
    iga_plan = ImplicitIGAContactPlan(
        dome_surf,
        dome_q,
        thickness=0.05,
        density=400.0,
        membrane_stiffness=5.0e4,
        bending_stiffness=5.0e4,
        gravity=(0.0, 0.0, 0.0),
        body_id=1,
    )
    iga = iga_plan.prepare()
    zero_iga = jnp.zeros_like(dome_q)
    iga_hist = IGAContactHistory(zero_iga, zero_iga)

    # Rigid rotation invariance of NURBS shell strain energy.
    theta = 0.5
    rot = jnp.asarray(
        (
            (np.cos(theta), -np.sin(theta), 0.0),
            (np.sin(theta), np.cos(theta), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=jnp.float64,
    )
    rot_disp = jnp.einsum("ij,uvj->uvi", rot, dome_q) - dome_q
    rot_eval = iga.evaluate(
        rot_disp, iga_hist, zero_iga, jnp.asarray(0.0, dtype=jnp.float64), None, None
    )
    assert bool(rot_eval.admissible)
    assert rot_eval.potential_energy is not None
    np.testing.assert_allclose(rot_eval.potential_energy, 0.0, atol=1.0e-22)

    # Free-floating elastic particle impacting curved free-floating NURBS dome (exact momentum!).
    dome_top = evaluate_nurbs_surface(dome_surf, dome_q, 0.5, 0.5)
    p_rest = (dome_top.point + 0.06 * dome_top.normal)[None, :]
    p_mass = 2.0
    p_space = phx.linalg.ArraySpace((1, 3), dtype=jnp.float64)

    def p_pot(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt: Array | None,
        args: Any,
    ) -> Array:
        del time, args
        if dt is None:
            return jnp.asarray(0.0, dtype=q.dtype)
        pred = acc + dt * hist
        return 0.5 * p_mass * jnp.sum((q - pred) ** 2) / (dt * dt)

    def p_eval(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt: Array | None,
        args: Any,
    ) -> ContactParticipantEvaluation:
        energy, res = jax.value_and_grad(p_pot)(q, hist, acc, time, dt, args)
        v_next = hist if dt is None else (q - acc) / dt
        ok = jnp.all(jnp.isfinite(res))
        return ContactParticipantEvaluation(
            res,
            v_next,
            energy,
            ok,
            ok,
            ok,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(0.0, dtype=q.dtype),
            jnp.asarray(1.0, dtype=q.dtype),
            jnp.asarray(0, dtype=jnp.int32),
            {},
        )

    def p_jvp(
        q: Array,
        dq: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt: Array | None,
        args: Any,
    ) -> Array:
        del q, hist, acc, time, args
        if dt is None:
            return jnp.zeros_like(dq)
        return p_mass * dq / (dt * dt)

    particle = make_implicit_contact_participant(
        p_space,
        p_eval,
        p_jvp,
        _particle_limit,
        participant_id="impactor-particle",
        potential_action=p_pot,
        potential_hvp_action=p_jvp,
    )
    p_geom = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                jnp.asarray((1000,), dtype=jnp.int64),
                ambient_dimension=3,
                body_ids=0,
                allow_isolated_vertices=True,
            ),
            p_rest,
            selection_collision_operator(p_space, jnp.asarray((0,), dtype=jnp.int32)),
        )
    )
    scene = ContactParticipantScene((p_geom, iga.geometry))
    rest_all = scene.positions((jnp.zeros((1, 3), dtype=jnp.float64), zero_iga))
    contact = phx.applications.contact.ConvergentContactPotentialPlan(0.1, 10.0).prepare(
        scene, rest_positions=rest_all
    )
    nurbs_binding = DirectNURBSContactBinding(
        dome_surf,
        0,
        iga_participant_index=1,
        activation_distance=0.1,
        stiffness=250.0,
    )
    # Zero mesh routes: 100% direct exact Point-NURBS contact with ZERO triangulated proxy!
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=0,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
        envelope_radius=0.5,
    )
    plan = MonolithicContactPlan(
        (particle, iga),
        scene,
        contact,
        search,
        phx.discretization.InclusionCCDPlan(time_tolerance=1.0e-8),
        geometry_owner_indices=(0, 1),
        fixed_geometry_states=(None, None),
        nurbs_contacts=(nurbs_binding,),
        policy=ContactSolvePolicy(
            merit="automatic",
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1.0e-9, relative_residual=1.0e-10
            ),
        ),
    )
    v0 = (-2.0 * dome_top.normal)[None, :]
    state = initialize_monolithic_contact_state(
        plan,
        (jnp.zeros((1, 3), dtype=jnp.float64), zero_iga),
        (v0, iga_hist),
    )
    dt = 0.02
    result = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan, state, dt)
    )
    assert bool(result.accepted)
    assert bool(result.diagnostics.potential_merit_used)
    assert float(result.contact.minimum_gap) > 0.0

    # Independent exact NURBS penetration check: point stays strictly outside curved dome!
    committed = result.commit()
    final_pt = p_rest[0] + committed.coordinates[0][0]
    final_q = dome_q + committed.coordinates[1]
    proj = project_point_onto_nurbs(dome_surf, final_q, final_pt)
    assert bool(proj.converged)
    assert float(proj.distance) > 0.0
    assert float(jnp.dot(final_pt - proj.surface_point, proj.normal)) > 0.0

    # Exact linear momentum conservation (free particle + free NURBS shell, zero external loads).
    p_init_mom = p_mass * v0[0]
    p_final_mom = p_mass * committed.histories[0][0]
    # Implicit Newmark uses backward-Euler (beta=1, gamma=1) or average-acc velocity;
    # check consistent shell impulse M_ctrl @ a_avg * dt matches momentum transfer!
    iga_final_hist = committed.histories[1]
    assert isinstance(iga_final_hist, IGAContactHistory)
    # Impulse balance: m_p * (v_p^{n+1} - v_p^n) + sum_I (M_ctrl @ a_iga^{n+1})_I * dt = 0
    # (for default Newmark beta=0.25, gamma=0.5: inertia force is M_ctrl @ a_{n+1}).
    shell_impulse = (
        jnp.sum(
            iga_plan.control_mass @ iga_final_hist.acceleration.reshape((-1, 3)), axis=0
        )
        * dt
    )
    particle_impulse = p_final_mom - p_init_mom
    np.testing.assert_allclose(particle_impulse + shell_impulse, 0.0, atol=1.0e-8)
    # Particle decelerated along normal due to impact with curved NURBS wall.
    assert float(jnp.dot(committed.histories[0][0] - v0[0], dome_top.normal)) > 1.0e-2


def _incline_monolithic_case(
    *,
    mu: float = 0.2,
    theta: float = 0.45,
    coupling: FrictionCouplingMode = "fully-implicit",
    forcing: ContactForcingStrategy = "fixed",
) -> tuple[MonolithicContactPlan, Any, dict[str, Array], Array, Array]:
    space = phx.linalg.ArraySpace((2, 2), dtype=jnp.float64)
    rest = (
        jnp.asarray(((-0.4, 0.08), (0.4, 0.08)), dtype=jnp.float64),
        jnp.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=jnp.float64),
    )
    rotation = jnp.asarray(
        ((np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta))),
        dtype=jnp.float64,
    )
    tangent, normal = rotation[:, 0], rotation[:, 1]
    geoms = tuple(
        LinearContactParticipant(
            PreparedCollisionSurface(
                CollisionSurfacePlan(
                    jnp.asarray((10 * idx, 10 * idx + 1), dtype=jnp.int64),
                    ambient_dimension=2,
                    edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
                    body_ids=idx,
                ),
                rest[idx] @ rotation.T,
                selection_collision_operator(space, jnp.asarray((0, 1), dtype=jnp.int32)),
            )
        )
        for idx in range(2)
    )
    scene = ContactParticipantScene(geoms)
    zeros = jnp.zeros((2, 2), dtype=jnp.float64)
    positions = scene.positions((zeros, zeros))
    contact = phx.applications.contact.ConvergentContactPotentialPlan(0.1, 20.0).prepare(
        scene, rest_positions=positions
    )
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=24,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
        envelope_radius=0.5,
    )
    epoch = search.build(scene, positions)
    init_force = contact.evaluate(
        positions, epoch, participant_states=(zeros, zeros)
    ).surface_force
    gravity = 9.81
    normal_load = jnp.sum(init_force[:2] @ normal)
    node_mass = normal_load / (2.0 * gravity * np.cos(theta))

    def eval_fn(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt: Array | None,
        args: dict[str, Array],
    ) -> ContactParticipantEvaluation:
        del time
        if dt is None:
            raise ValueError("Incremental only.")
        res = args["node_mass"] * (
            (q - acc - dt * hist) / (dt * dt) - args["gravity"][None, :]
        )
        pred = acc + dt * hist
        pot = 0.5 * args["node_mass"] * jnp.sum((q - pred) ** 2) / (dt * dt) - args[
            "node_mass"
        ] * jnp.sum(q * args["gravity"][None, :])
        ok = jnp.all(jnp.isfinite(res))
        return ContactParticipantEvaluation(
            res,
            (q - acc) / dt,
            pot,
            ok,
            ok,
            ok,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(0.0, dtype=q.dtype),
            dt,
            jnp.asarray(0, dtype=jnp.int32),
            {},
        )

    def jvp_fn(
        q: Array,
        dq: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt: Array | None,
        args: dict[str, Array],
    ) -> Array:
        del q, hist, acc, time
        if dt is None:
            raise ValueError("Incremental only.")
        return args["node_mass"] * dq / (dt * dt)

    def pot_fn(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt: Array | None,
        args: dict[str, Array],
    ) -> Array:
        energy = eval_fn(q, hist, acc, time, dt, args).potential_energy
        if energy is None:
            raise ValueError("Expected incline potential energy.")
        return energy

    participant = make_implicit_contact_participant(
        space,
        eval_fn,
        jvp_fn,
        _particle_limit,
        participant_id="incline-slider",
        potential_action=pot_fn,
        potential_hvp_action=jvp_fn,
    )
    friction = LaggedCoulombFrictionPlan(
        mu, 1.0e-3, maximum_lag_iterations=8, lag_tolerance=1.0e-10
    ).prepare(scene, contact)
    plan = MonolithicContactPlan(
        (participant,),
        scene,
        contact,
        search,
        phx.discretization.InclusionCCDPlan(time_tolerance=1.0e-8),
        geometry_owner_indices=(0, None),
        fixed_geometry_states=(None, zeros),
        friction=friction,
        policy=ContactSolvePolicy(
            merit="automatic",
            friction_coupling=coupling,
            forcing_strategy=forcing,
            maximum_lag_iterations=8,
            lag_tolerance=1.0e-10,
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1.0e-11, relative_residual=1.0e-12
            ),
        ),
    )
    velocity = jnp.broadcast_to(-tangent, zeros.shape)
    state = initialize_monolithic_contact_state(plan, (zeros,), (velocity,))
    args = {
        "node_mass": node_mass,
        "gravity": jnp.asarray((0.0, -gravity), dtype=jnp.float64),
    }
    return plan, state, args, tangent, normal


def test_fully_implicit_friction_single_loop_and_exact_grad_wrt_mu() -> None:
    # Verify smooth tangent direction at zero and away from zero.
    np.testing.assert_allclose(
        smooth_coulomb_tangent_direction(jnp.zeros((2,), dtype=jnp.float64), 1.0e-3),
        0.0,
        atol=1.0e-15,
    )
    plan_fi, state_fi, args_fi, tangent, _ = _incline_monolithic_case(
        mu=0.2, theta=0.45, coupling="fully-implicit"
    )
    plan_lag, state_lag, args_lag, _, _ = _incline_monolithic_case(
        mu=0.2, theta=0.45, coupling="lagged"
    )
    dt = 2.0e-3
    prep_fi = prepare_monolithic_contact_step(plan_fi, state_fi, dt, args=args_fi)
    res_fi = solve_monolithic_contact_step(prep_fi)
    res_lag = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan_lag, state_lag, dt, args=args_lag)
    )
    assert bool(res_fi.accepted)
    assert bool(res_lag.accepted)
    # Single monolithic Newton-GMRES loop: zero outer lagged iterations!
    assert int(res_fi.diagnostics.lag_iterations) == 1
    assert float(res_fi.diagnostics.lag_residual) == 0.0
    assert not bool(res_fi.diagnostics.potential_merit_used)
    assert float(res_fi.diagnostics.final_residual_norm) < 1.0e-10

    # Verify genuinely nonsymmetric monolithic Jacobian at the sliding solution (v_t != 0)!
    cols = []
    for idx in range(4):
        seed = (jnp.eye(4, dtype=jnp.float64)[idx].reshape((2, 2)),)
        cols.append(
            prep_fi.residual_jvp(res_fi.candidate.coordinates, seed, args_fi)[0].reshape(
                (-1,)
            )
        )
    jac = jnp.stack(cols, axis=1)
    assert float(jnp.linalg.norm(jac - jac.T)) > 1.0e-2

    # Sliding acceleration matches analytical Coulomb law g*sin(theta) - mu*g*cos(theta).
    vel0 = state_fi.histories[0]
    acc_fi = jnp.mean((res_fi.commit().histories[0] - vel0) @ (-tangent)) / dt
    acc_ref = 9.81 * np.sin(0.45) - 0.2 * 9.81 * np.cos(0.45)
    np.testing.assert_allclose(acc_fi, acc_ref, rtol=3.0e-3, atol=1.0e-4)

    # Exact jax.grad sensitivity of sliding displacement & tangential reaction wrt mu!
    def sliding_displacement_and_reaction(mu_val: Array) -> tuple[Array, Array]:
        updated_args = {**args_fi, "friction_coefficient": mu_val}
        updated_prep = eqx.tree_at(lambda p: p.args, prep_fi, updated_args)
        solved = solve_monolithic_contact_step(updated_prep)
        disp_down = jnp.mean(solved.candidate.coordinates[0] @ (-tangent))
        assert solved.friction is not None
        tan_reaction = jnp.sum(solved.friction.surface_force[:2] @ tangent)
        return disp_down, tan_reaction

    mu0 = jnp.asarray(0.2, dtype=jnp.float64)
    grad_disp = jax.grad(lambda m: sliding_displacement_and_reaction(m)[0])(mu0)
    grad_react = jax.grad(lambda m: sliding_displacement_and_reaction(m)[1])(mu0)
    eps = 1.0e-5
    d_plus, r_plus = sliding_displacement_and_reaction(mu0 + eps)
    d_minus, r_minus = sliding_displacement_and_reaction(mu0 - eps)
    fd_disp = (d_plus - d_minus) / (2.0 * eps)
    fd_react = (r_plus - r_minus) / (2.0 * eps)
    np.testing.assert_allclose(grad_disp, fd_disp, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(grad_react, fd_react, rtol=1.0e-6, atol=1.0e-9)
    # Increasing mu must reduce downhill sliding displacement and increase tangential reaction!
    assert float(grad_disp) < 0.0
    assert float(grad_react) > 0.0

    # Also verify exact implicit sensitivity via _sensitivity.py (JVP & VJP wrt mu in args)!
    args_with_mu = {**args_fi, "friction_coefficient": mu0}
    prep_mu = prepare_monolithic_contact_step(plan_fi, state_fi, dt, args=args_with_mu)
    res_mu = solve_monolithic_contact_step(prep_mu)
    tangent_args = {
        "node_mass": jnp.zeros_like(args_fi["node_mass"]),
        "gravity": jnp.zeros_like(args_fi["gravity"]),
        "friction_coefficient": jnp.ones((), dtype=jnp.float64),
    }
    sens_jvp = monolithic_contact_solution_jvp(
        plan_fi, res_mu, args_with_mu, tangent_args
    )
    assert bool(sens_jvp.successful)
    jvp_disp = jnp.mean(sens_jvp.value[0] @ (-tangent))
    np.testing.assert_allclose(jvp_disp, fd_disp, rtol=1.0e-6, atol=1.0e-9)
    cotangent = (jnp.broadcast_to(-0.5 * tangent, (2, 2)),)
    sens_vjp = monolithic_contact_solution_vjp(plan_fi, res_mu, args_with_mu, cotangent)
    assert bool(sens_vjp.successful)
    np.testing.assert_allclose(
        sens_vjp.value["friction_coefficient"], fd_disp, rtol=1.0e-6, atol=1.0e-9
    )

    # Potential merit must fail-closed under fully-implicit friction.
    with pytest.raises(ValueError, match="Potential"):
        bad_plan = eqx.tree_at(
            lambda p: p.policy,
            plan_fi,
            ContactSolvePolicy(merit="potential", friction_coupling="fully-implicit"),
        )
        bad_state = initialize_monolithic_contact_state(
            bad_plan, state_fi.coordinates, state_fi.histories
        )
        prepare_monolithic_contact_step(bad_plan, bad_state, dt, args=args_fi)


@pytest.mark.strict_jax
def test_axisymmetric_and_fbar_mpm_radial_metric_and_locking_free_response() -> None:
    # 1. Exact axisymmetric 2*pi*r radial metric weighting & uniform radial expansion hoop stretch.
    r_vals = np.asarray((0.25, 0.75, 0.25, 0.75), dtype=np.float64)
    z_vals = np.asarray((0.25, 0.25, 0.75, 0.75), dtype=np.float64)
    pts = np.stack((r_vals, z_vals), axis=-1)
    base_vol = np.full((4,), 0.25, dtype=np.float64)  # 4 particles cover 1x1 (r,z) domain
    ring_vol = axisymmetric_radial_metric_weights(pts, base_vol)
    # Integral of 2*pi*r over [0, 1] x [0, 1] = pi * 1^2 * 1 = pi!
    np.testing.assert_allclose(jnp.sum(ring_vol), np.pi, rtol=1.0e-14)

    cart_plan = AxisymmetricFBarMPMContactPlan.from_uniform_2d_grid(
        (0.0, 0.0), (1.0, 1.0), (1, 1), pts, base_vol, density=2.0
    )
    axi_plan = AxisymmetricFBarMPMContactPlan.from_uniform_2d_grid(
        (0.0, 0.0),
        (1.0, 1.0),
        (1, 1),
        pts,
        base_vol,
        density=2.0,
        coordinate_system="axisymmetric",
    )
    # Cartesian default preserves base volumes 100%; axisymmetric scales by 2*pi*r!
    np.testing.assert_allclose(
        cart_plan.physical_particle_volumes, base_vol, atol=1.0e-15
    )
    np.testing.assert_allclose(jnp.sum(axi_plan.nodal_mass), 2.0 * np.pi, rtol=1.0e-13)

    # Check axisymmetric hoop stretch F_theta = 1 + alpha under uniform radial expansion u_r = alpha * r.
    axi_part = axi_plan.prepare()
    alpha = 0.05
    u_radial = jnp.stack(
        (
            alpha * axi_plan.node_positions[:, 0],
            jnp.zeros_like(axi_plan.node_positions[:, 1]),
        ),
        axis=-1,
    )
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (4, 3, 3))
    hist = AxisymmetricFBarMPMHistory(jnp.zeros_like(u_radial), eye3)
    eval_axi = axi_part.evaluate(
        u_radial,
        hist,
        jnp.zeros_like(u_radial),
        jnp.asarray(0.0, dtype=jnp.float64),
        None,
        None,
    )
    assert bool(eval_axi.admissible)
    trial_hist = eval_axi.trial_history
    assert isinstance(trial_hist, AxisymmetricFBarMPMHistory)
    np.testing.assert_allclose(
        trial_hist.deformation_gradient[:, 0, 0], 1.0 + alpha, atol=1.0e-14
    )
    np.testing.assert_allclose(
        trial_hist.deformation_gradient[:, 2, 2], 1.0 + alpha, atol=1.0e-14
    )

    # 2. F-bar volumetric locking alleviation for near-incompressible Neo-Hookean (nu = 0.495)!
    nu = 0.495
    mu_e = 1.0e3
    lam_e = 2.0 * mu_e * nu / (1.0 - 2.0 * nu)  # lambda / mu = 99.0!
    # Verify exact det(F_bar) == J_bar identity.
    f_sample = jnp.asarray(
        (
            np.diag((1.08, 0.96, 1.0)),
            np.diag((0.92, 1.04, 1.0)),
            np.diag((1.05, 0.98, 1.0)),
            np.diag((0.95, 1.02, 1.0)),
        ),
        dtype=jnp.float64,
    )
    f_bar, j_loc, j_bar = f_bar_deformation_gradient(
        f_sample, jnp.zeros((4,), dtype=jnp.int32), base_vol, cell_count=1
    )
    det_fbar = jax.vmap(jnp.linalg.det)(f_bar)
    np.testing.assert_allclose(det_fbar, j_bar, rtol=1.0e-14, atol=1.0e-14)
    assert float(jnp.max(jnp.abs(j_loc - j_bar))) > 1.0e-2

    # Pure bending of a near-incompressible (nu = 0.495) 1-cell 2x2-particle patch:
    # Bottom edge (y=0) fixed; bending couple applied to top edge nodes.
    fixed_mask = np.zeros((4, 2), dtype=np.bool_)
    # Node order in _uniform_2d_bilinear_transfer: (0,0), (0,1), (1,0), (1,1).
    fixed_mask[0, :] = True  # (0, 0)
    fixed_mask[2, :] = True  # (1, 0)
    plan_std = AxisymmetricFBarMPMContactPlan.from_uniform_2d_grid(
        (0.0, 0.0),
        (1.0, 1.0),
        (1, 1),
        pts,
        base_vol,
        shear_modulus=mu_e,
        lame_lambda=lam_e,
        volumetric_mode="standard",
        fixed_node_mask=fixed_mask,
    )
    plan_fbar = AxisymmetricFBarMPMContactPlan.from_uniform_2d_grid(
        (0.0, 0.0),
        (1.0, 1.0),
        (1, 1),
        pts,
        base_vol,
        shear_modulus=mu_e,
        lame_lambda=lam_e,
        volumetric_mode="f-bar",
        fixed_node_mask=fixed_mask,
    )
    part_std = plan_std.prepare()
    part_fbar = plan_fbar.prepare()

    # Pure volume-preserving bending mode on top nodes: (0,1) moves +y, (1,1) moves -y
    # (cell average dV = 0, but left particles stretch and right particles compress -> locks standard!).
    bend_u = jnp.asarray(
        ((0.0, 0.0), (0.0, 0.04), (0.0, 0.0), (0.0, -0.04)), dtype=jnp.float64
    )
    z_u = jnp.zeros_like(bend_u)
    h0 = AxisymmetricFBarMPMHistory(z_u, eye3)
    e_std = part_std.potential(
        bend_u, h0, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, None
    )
    e_fbar = part_fbar.potential(
        bend_u, h0, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, None
    )
    # Standard element locks (energy O(lambda) ~ 99x mu); F-bar eliminates parasitic volumetric energy!
    assert float(e_std) > 10.0 * float(e_fbar)

    # Solve static equilibrium under bending couple via NewtonKrylov and compare deflections!
    couple = jnp.asarray(
        ((0.0, 0.0), (0.0, 15.0), (0.0, 0.0), (0.0, -15.0)), dtype=jnp.float64
    )
    solver = phx.nonlinear.NewtonKrylov()
    term = phx.nonlinear.NonlinearTermination(
        absolute_residual=1.0e-9, relative_residual=1.0e-10
    )
    sol_std = solver.solve(
        phx.nonlinear.NonlinearSystemProblem(
            lambda u, a: (
                part_std.evaluate(
                    u, h0, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, a
                ).residual
            ),
            state_space=part_std.dof_space,
            residual_space=phx.linalg.DualSpace(part_std.dof_space),
        ),
        z_u,
        termination=term,
        args={"nodal_force": couple},
    )
    sol_fbar = solver.solve(
        phx.nonlinear.NonlinearSystemProblem(
            lambda u, a: (
                part_fbar.evaluate(
                    u, h0, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, a
                ).residual
            ),
            state_space=part_fbar.dof_space,
            residual_space=phx.linalg.DualSpace(part_fbar.dof_space),
        ),
        z_u,
        termination=term,
        args={"nodal_force": couple},
    )
    assert bool(sol_std.successful) and bool(sol_fbar.successful)
    # F-bar bending deflection is dramatically larger (locking-free) than locked standard MPM!
    assert float(sol_fbar.state[1, 1]) > 5.0 * float(sol_std.state[1, 1])


def test_particle_physical_convergence_norm_and_eisenstat_walker_forcing() -> None:
    # 1. Direct verification of particle_physical_step_norm vs grid_dof_inf_step_norm.
    p_prev = jnp.asarray(((0.0, 0.0), (1.0, 0.0)), dtype=jnp.float64)
    p_cand = jnp.asarray(((1.0e-7, 0.0), (1.0, 2.0e-7)), dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    phys = particle_physical_step_norm(p_prev, p_cand, dt, reference_velocity=2.0)
    np.testing.assert_allclose(phys, 2.0e-7 / (0.01 * 2.0), rtol=1.0e-14)

    # 2. Tiny-mass background boundary node stalls raw grid-DOF convergence,
    # while particle-referenced physical norm converges cleanly!
    # 3 grid nodes: nodes 0,1 carry active material vertices (weight 1.0);
    # node 2 is a tiny-mass (1e-12) ghost background node with weakly nonlinear cubic residual.
    g_space = phx.linalg.ArraySpace((3, 2), dtype=jnp.float64)
    mass_vec = jnp.asarray((1.0, 1.0, 1.0e-12), dtype=jnp.float64)

    def ghost_eval(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt_v: Array | None,
        args: Any,
    ) -> ContactParticipantEvaluation:
        del hist, acc, time, args
        dt_eff = jnp.asarray(0.01, dtype=q.dtype) if dt_v is None else dt_v
        # Active nodes 0,1 have linear elastic equilibrium; tiny-mass node 2 has slow cubic root
        # q_2^3 = 0 starting at q_2 = 0.05 (rate 2/3 per step, so 4 steps leaves raw grid step huge!).
        r_active = (mass_vec[:2, None] / (dt_eff * dt_eff)) * q[:2] - jnp.asarray(
            ((10.0, -5.0), (10.0, -5.0)), dtype=q.dtype
        )
        r_ghost = (q[2:3] - 0.0) ** 3 + 1.0e-14 * q[2:3]
        res = jnp.concatenate((r_active, r_ghost), axis=0)
        ok = jnp.all(jnp.isfinite(res))
        return ContactParticipantEvaluation(
            res,
            q / dt_eff,
            None,
            ok,
            ok,
            ok,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(jnp.inf, dtype=q.dtype),
            dt_eff,
            jnp.asarray(0, dtype=jnp.int32),
            {},
        )

    def ghost_jvp(
        q: Array,
        dq: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt_v: Array | None,
        args: Any,
    ) -> Array:
        return jax.jvp(
            lambda x: ghost_eval(x, hist, acc, time, dt_v, args).residual, (q,), (dq,)
        )[1]

    ghost_part = make_implicit_contact_participant(
        g_space, ghost_eval, ghost_jvp, _particle_limit, participant_id="tiny-mass-grid"
    )
    # Collision geometry references ONLY the 2 real material vertices (nodes 0 and 1)!
    geom_active = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                jnp.asarray((0, 1), dtype=jnp.int64),
                ambient_dimension=2,
                edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
                body_ids=0,
            ),
            jnp.asarray(((-0.4, 0.25), (0.4, 0.25)), dtype=jnp.float64),
            selection_collision_operator(g_space, jnp.asarray((0, 1), dtype=jnp.int32)),
        )
    )
    floor_space = phx.linalg.ArraySpace((2, 2), dtype=jnp.float64)
    geom_floor = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                jnp.asarray((2, 3), dtype=jnp.int64),
                ambient_dimension=2,
                edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
                body_ids=1,
            ),
            jnp.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=jnp.float64),
            selection_collision_operator(
                floor_space, jnp.asarray((0, 1), dtype=jnp.int32)
            ),
        )
    )
    scene = ContactParticipantScene((geom_active, geom_floor))
    q0 = jnp.asarray(((0.0, 0.0), (0.0, 0.0), (0.5, 0.5)), dtype=jnp.float64)
    zeros_floor = jnp.zeros((2, 2), dtype=jnp.float64)
    contact = phx.applications.contact.ConvergentContactPotentialPlan(0.1, 20.0).prepare(
        scene, rest_positions=scene.positions((q0, zeros_floor))
    )
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=16,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
        envelope_radius=0.5,
    )
    tight_term = phx.nonlinear.NonlinearTermination(
        absolute_residual=1.0e-12, relative_residual=1.0e-12, maximum_steps=4
    )
    plan_inf = MonolithicContactPlan(
        (ghost_part,),
        scene,
        contact,
        search,
        phx.discretization.InclusionCCDPlan(),
        geometry_owner_indices=(0, None),
        fixed_geometry_states=(None, zeros_floor),
        policy=ContactSolvePolicy(
            merit="residual",
            convergence_norm="step-inf",
            termination=tight_term,
        ),
    )
    plan_phys = MonolithicContactPlan(
        (ghost_part,),
        scene,
        contact,
        search,
        phx.discretization.InclusionCCDPlan(),
        geometry_owner_indices=(0, None),
        fixed_geometry_states=(None, zeros_floor),
        policy=ContactSolvePolicy(
            merit="residual",
            convergence_norm="particle-physical",
            reference_velocity=1.0,
            physical_step_tolerance=1.0e-8,
            termination=tight_term,
        ),
    )
    st_inf = initialize_monolithic_contact_state(plan_inf, (q0,), (jnp.zeros_like(q0),))
    st_phys = initialize_monolithic_contact_state(plan_phys, (q0,), (jnp.zeros_like(q0),))
    res_inf = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan_inf, st_inf, 0.01)
    )
    res_phys = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan_phys, st_phys, 0.01)
    )
    # Raw grid-DOF norm stalls due to slow tiny-mass background node; particle-physical accepts!
    assert not bool(res_inf.accepted)
    assert bool(res_phys.accepted)
    assert float(res_phys.diagnostics.physical_step_norm) <= 1.0e-8
    # Confirm raw grid step on the tiny-mass node was still much larger than physical particle step!
    raw_grid_step = grid_dof_inf_step_norm(
        st_phys.coordinates, res_phys.candidate.coordinates, 0.01
    )
    assert float(raw_grid_step) > 1.0e2 * float(res_phys.diagnostics.physical_step_norm)

    # 3. Eisenstat-Walker forcing schedule monotonicity, safeguard, clipping & monolithic solve!
    eta = jnp.asarray(0.5, dtype=jnp.float64)
    residuals = (1.0, 0.4, 0.1, 1.0e-3, 1.0e-7, 1.0e-12)
    etas = [float(eta)]
    for prev_r, curr_r in zip(residuals[:-1], residuals[1:], strict=True):
        next_eta = eisenstat_walker_forcing_term(
            eta, prev_r, curr_r, gamma=0.9, eta_min=1.0e-8, eta_max=0.5
        )
        # Verify safeguard eta_k >= clip(gamma * eta_{k-1}^2, eta_min, eta_max).
        safeguard = min(max(0.9 * float(eta) ** 2, 1.0e-8), 0.5)
        assert float(next_eta) >= safeguard - 1.0e-15
        assert 1.0e-8 <= float(next_eta) <= 0.5
        assert float(next_eta) <= float(eta) + 1.0e-15
        eta = next_eta
        etas.append(float(eta))
    assert etas[-1] == pytest.approx(1.0e-8)

    plan_ew, st_ew, args_ew, _, _ = _incline_monolithic_case(
        mu=0.2, theta=0.45, coupling="fully-implicit", forcing="eisenstat-walker"
    )
    plan_fx, st_fx, args_fx, _, _ = _incline_monolithic_case(
        mu=0.2, theta=0.45, coupling="fully-implicit", forcing="fixed"
    )
    r_ew = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan_ew, st_ew, 2.0e-3, args=args_ew)
    )
    r_fx = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan_fx, st_fx, 2.0e-3, args=args_fx)
    )
    assert bool(r_ew.accepted) and bool(r_fx.accepted)
    np.testing.assert_allclose(
        r_ew.commit().coordinates[0],
        r_fx.commit().coordinates[0],
        rtol=1.0e-8,
        atol=1.0e-10,
    )
    assert int(r_ew.diagnostics.linear_iterations) <= int(
        r_fx.diagnostics.linear_iterations
    )


def test_pressure_controlled_abd_platen_achieves_target_confining_pressure() -> None:
    # Build a 3-D tetrahedral ABD platen resting just above a fixed horizontal foundation (z = 0).
    # Platen bottom face lies at z = 0.06 with outward normal n_platen = (0, 0, +1),
    # so F_platen = -p_target * A_platen * (0, 0, +1) pushes platen downward into contact!
    controls = np.asarray(
        (
            (
                (0.0, 0.0, 0.06),
                (1.0, 0.0, 0.06),
                (0.0, 1.0, 0.06),
                (0.0, 0.0, 1.06),
            ),
        ),
        dtype=np.float64,
    )
    platen_topology = CollisionSurfacePlan(
        np.arange(4, dtype=np.int64),
        ambient_dimension=3,
        faces=np.asarray(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32),
        body_ids=0,
        participant_ids=0,
    )
    high = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
    low = (5.0 - np.sqrt(5.0)) / 20.0
    shapes = np.full((4, 4), low, dtype=np.float64)
    np.fill_diagonal(shapes, high)
    mat_coords = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    abd_plan = AffineBodyPlan(
        platen_topology,
        controls,
        mat_coords,
        np.zeros(4, dtype=np.int32),
        shapes[None, :, :],
        np.full((1, 4), 1.0 / 24.0, dtype=np.float64),
        np.asarray((2.0,), dtype=np.float64),
        np.asarray((1.0e4,), dtype=np.float64),
        gravity=(0.0, 0.0, 0.0),
    )
    area = 0.5  # bottom triangle area
    p_target = 12.0
    platen_plan = PressureControlledABDPlatenPlan(
        abd_plan,
        (0.0, 0.0, 1.0),
        area,
        p_target,
        constraint_stiffness=1.0e6,
    )
    np.testing.assert_allclose(
        platen_plan.platen_force(),
        jnp.asarray(((0.0, 0.0, -p_target * area),)),
        atol=1.0e-14,
    )
    platen = platen_plan.prepare()

    # Fixed rigid foundation triangle at z = 0 spanning [-1, 2] x [-1, 2].
    floor_space = phx.linalg.ArraySpace((4, 3), dtype=jnp.float64)
    floor_rest = jnp.asarray(
        ((-1.0, -1.0, 0.0), (2.0, -1.0, 0.0), (2.0, 2.0, 0.0), (-1.0, 2.0, 0.0)),
        dtype=jnp.float64,
    )
    floor_geom = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                np.arange(10, 14, dtype=np.int64),
                ambient_dimension=3,
                faces=np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32),
                body_ids=1,
                participant_ids=1,
            ),
            floor_rest,
            selection_collision_operator(floor_space, jnp.arange(4, dtype=jnp.int32)),
        )
    )
    scene = ContactParticipantScene((platen.geometry, floor_geom))
    q_platen0 = jnp.zeros((1, 4, 3), dtype=jnp.float64)
    q_floor0 = jnp.zeros((4, 3), dtype=jnp.float64)
    contact = phx.applications.contact.ConvergentContactPotentialPlan(0.1, 200.0).prepare(
        scene, rest_positions=scene.positions((q_platen0, q_floor0))
    )
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=0,
        edge_edge_capacity=64,
        face_vertex_capacity=64,
        activation_distance=0.1,
        envelope_radius=0.5,
    )
    plan = MonolithicContactPlan(
        (platen,),
        scene,
        contact,
        search,
        phx.discretization.InclusionCCDPlan(time_tolerance=1.0e-8),
        geometry_owner_indices=(0, None),
        fixed_geometry_states=(None, q_floor0),
        policy=ContactSolvePolicy(
            merit="potential",
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1.0e-9, relative_residual=1.0e-10
            ),
        ),
    )
    hist = AffineBodyHistory(q_platen0, q_platen0)
    state = initialize_monolithic_contact_state(plan, (q_platen0,), (hist,))
    eq_res = solve_monolithic_contact_equilibrium(
        prepare_monolithic_contact_equilibrium(plan, state)
    )
    assert bool(eq_res.accepted)
    assert float(eq_res.contact.minimum_gap) > 0.0

    # Achieved confining pressure equals p_target exactly (zero normal bias)!
    achieved = platen_normal_stress(platen_plan, eq_res.contact.state_force[0])
    np.testing.assert_allclose(
        achieved, jnp.asarray((p_target,)), rtol=1.0e-6, atol=1.0e-6
    )

    # Zero lateral drift and zero affine distortion of the platen controls!
    u_final = eq_res.commit().coordinates[0][0]
    np.testing.assert_allclose(u_final[:, :2], 0.0, atol=1.0e-5)
    np.testing.assert_allclose(u_final[:, 2] - jnp.mean(u_final[:, 2]), 0.0, atol=1.0e-5)

    # Dynamic pressure ramp via args also achieves the new target confining pressure
    # and compresses the platen strictly further downward!
    p_target_2 = 24.0
    eq_res_2 = solve_monolithic_contact_equilibrium(
        prepare_monolithic_contact_equilibrium(
            plan,
            state,
            args={"target_pressure": jnp.asarray((p_target_2,), dtype=jnp.float64)},
        )
    )
    assert bool(eq_res_2.accepted)
    achieved_2 = platen_normal_stress(platen_plan, eq_res_2.contact.state_force[0])
    np.testing.assert_allclose(
        achieved_2, jnp.asarray((p_target_2,)), rtol=1.0e-6, atol=1.0e-6
    )
    u_final_2 = eq_res_2.commit().coordinates[0][0]
    assert float(jnp.mean(u_final_2[:, 2])) < float(jnp.mean(u_final[:, 2]))


@pytest.mark.strict_jax
def test_nurbs_projection_jit_zero_distance_grad_knots_and_clamped_friction() -> None:
    """NURBS projection is JIT-safe, AD-safe at dist==0, rejects extra endpoint knots,
    and uses actual contact separation normal on boundary-clamped friction contacts."""
    surface, controls = _rational_cylinder_patch()
    proj_jit = eqx.filter_jit(lambda pt: project_point_onto_nurbs(surface, controls, pt))
    surface_pt = evaluate_nurbs_surface(surface, controls, 0.4, 0.6).point
    proj = proj_jit(surface_pt)
    assert bool(proj.converged)
    assert float(proj.distance) < 1.0e-12

    # Double-where safe sqrt prevents 0 * inf = NaN in reverse-mode AD at exact zero distance.
    grad_dist = jax.grad(
        lambda pt: project_point_onto_nurbs(surface, controls, pt).distance
    )(surface_pt)
    assert bool(jnp.all(jnp.isfinite(grad_dist)))

    # Extra endpoint knot multiplicity (degree+2 copies at upper end) must be rejected fail-closed.
    with pytest.raises(ValueError, match="multiplicity"):
        NURBSSurfaceGeometry(
            np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64),
            np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
            degree_u=2,
            degree_v=1,
            weights=np.ones((4, 2), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="multiplicity"):
        NURBSSurfaceGeometry(
            np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
            np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
            degree_u=2,
            degree_v=1,
            weights=np.ones((4, 2), dtype=np.float64),
        )

    # Boundary-clamped NURBS friction uses actual separation normal (not flat surface normal).
    flat_surf = NURBSSurfaceGeometry(
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        degree_u=1,
        degree_v=1,
        weights=np.ones((2, 2), dtype=np.float64),
    )
    flat_ctrl = jnp.asarray(
        (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))),
        dtype=jnp.float64,
    )
    binding = DirectNURBSContactBinding(
        flat_surf,
        0,
        activation_distance=0.1,
        stiffness=100.0,
        friction_coefficient=0.5,
        velocity_threshold=1.0e-4,
        fixed_control_points=flat_ctrl,
    )
    # Query point is past the x=1 patch edge: closest point is (1.0, 0.5, 0.0),
    # so actual separation normal is (0.6, 0.0, 0.8), distinct from surface normal (0, 0, 1).
    q_pt = jnp.asarray(((1.03, 0.5, 0.04),), dtype=jnp.float64)
    v_along_sep = jnp.asarray(((0.6, 0.0, 0.8),), dtype=jnp.float64)
    eval_jit = eqx.filter_jit(
        lambda q, v: evaluate_direct_nurbs_contact(
            binding, q, flat_ctrl, query_velocities=v
        )
    )
    res_sep = eval_jit(q_pt, v_along_sep)
    assert bool(res_sep.successful)
    assert int(res_sep.active_contacts) == 1
    # Purely normal separation velocity must generate near-zero tangential friction force
    # (surface normal (0, 0, 1) would erroneously generate ~O(10^2) tangential friction!).
    np.testing.assert_allclose(res_sep.friction_query_force, 0.0, atol=1.0e-7)
    # Orthogonal velocity tangent to the boundary-clamped separation normal generates strong friction.
    v_tang = jnp.asarray(((-0.8, 0.0, 0.6),), dtype=jnp.float64)
    res_tang = eval_jit(q_pt, v_tang)
    assert bool(res_tang.successful)
    assert float(jnp.linalg.norm(res_tang.friction_query_force)) > 1.0
    assert float(jnp.sum(res_tang.friction_query_force * v_tang)) < -1.0


@pytest.mark.strict_jax
def test_axisymmetric_fbar_mpm_multistep_plane_strain_jit_and_step_limit() -> None:
    """Total-Lagrangian MPM avoids multi-step F squaring, preserves 2D F33==1 under F-bar,
    compiles under JIT, and conservatively bounds non-monotone interior inversions."""
    pts = np.asarray(
        ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)), dtype=np.float64
    )
    base_vol = np.full((4,), 0.25, dtype=np.float64)

    # 1. JIT-compiled f_bar_deformation_gradient with explicit cell_count.
    f_sample = jnp.asarray(
        (
            np.diag((1.10, 0.95)),
            np.diag((0.90, 1.05)),
            np.diag((1.05, 0.96)),
            np.diag((0.95, 1.04)),
        ),
        dtype=jnp.float64,
    )
    fbar_jit = jax.jit(
        lambda f_in: f_bar_deformation_gradient(
            f_in, jnp.zeros((4,), dtype=jnp.int32), base_vol, cell_count=1
        )
    )
    f_bar2, _, j_bar2 = fbar_jit(f_sample)
    np.testing.assert_allclose(jax.vmap(jnp.linalg.det)(f_bar2), j_bar2, rtol=1.0e-14)

    # 2. Multi-step evaluation at the SAME total displacement must NOT square F!
    plan_fbar = AxisymmetricFBarMPMContactPlan.from_uniform_2d_grid(
        (0.0, 0.0),
        (1.0, 1.0),
        (1, 1),
        pts,
        base_vol,
        shear_modulus=1.0e3,
        lame_lambda=2.0e4,
        coordinate_system="cartesian",
        volumetric_mode="f-bar",
    )
    part_fbar = plan_fbar.prepare()
    u_stretch = jnp.asarray(
        ((0.0, 0.0), (0.0, 0.0), (0.2, 0.0), (0.2, 0.0)), dtype=jnp.float64
    )
    z_u = jnp.zeros_like(u_stretch)
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (4, 3, 3))
    h0 = AxisymmetricFBarMPMHistory(z_u, eye3)
    eval_jit = eqx.filter_jit(part_fbar.evaluate)
    ev1 = eval_jit(u_stretch, h0, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, None)
    ev2 = eval_jit(
        u_stretch,
        ev1.trial_history,
        u_stretch,
        jnp.asarray(1.0, dtype=jnp.float64),
        None,
        None,
    )
    assert isinstance(ev1.trial_history, AxisymmetricFBarMPMHistory)
    assert isinstance(ev2.trial_history, AxisymmetricFBarMPMHistory)
    np.testing.assert_allclose(
        ev1.trial_history.deformation_gradient[:, 0, 0], 1.2, atol=1.0e-14
    )
    np.testing.assert_allclose(
        ev2.trial_history.deformation_gradient[:, 0, 0], 1.2, atol=1.0e-14
    )
    assert ev1.potential_energy is not None and ev2.potential_energy is not None
    np.testing.assert_allclose(ev2.potential_energy, ev1.potential_energy, rtol=1.0e-14)

    # 3. 2D Cartesian F-bar under non-uniform bending MUST preserve plane strain F33 == 1.0!
    u_bend = jnp.asarray(
        ((0.0, 0.0), (0.0, 0.08), (0.0, 0.0), (0.0, -0.08)), dtype=jnp.float64
    )
    ev_bend = eval_jit(u_bend, h0, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, None)
    assert isinstance(ev_bend.trial_history, AxisymmetricFBarMPMHistory)
    np.testing.assert_allclose(
        ev_bend.trial_history.deformation_gradient[:, 2, 2], 1.0, atol=1.0e-15
    )

    # 4. Non-monotone step_limit: F(s) = diag(1 - 4s, 1 - 4s) has det(F(s)) = (1 - 4s)^2,
    # which is 0 at s = 0.25 while strictly positive (+1 at s=0.5, +9 at s=1.0)!
    # A conservative enclosure MUST stop strictly before s = 0.25 (never return 1.0).
    delta_nonmono = jnp.asarray(
        ((0.0, 0.0), (0.0, -4.0), (-4.0, 0.0), (-4.0, -4.0)), dtype=jnp.float64
    )
    lim_jit = eqx.filter_jit(part_fbar.step_limit)
    lim = lim_jit(
        z_u, delta_nonmono, z_u, jnp.asarray(0.0, dtype=jnp.float64), None, None
    )
    assert bool(lim.successful) and bool(lim.conservative)
    assert lim.guarantee.level == ContactGuaranteeLevel.ENCLOSURE_CONSERVATIVE
    assert 0.20 < float(lim.maximum_step) < 0.25


@pytest.mark.strict_jax
def test_iga_participant_jit_and_nonmonotone_step_limit() -> None:
    """ImplicitIGAContactParticipant compiles under JIT and conservatively brackets
    non-monotone surface area-element folds."""
    flat_surf = NURBSSurfaceGeometry(
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        degree_u=1,
        degree_v=1,
        weights=np.ones((2, 2), dtype=np.float64),
    )
    flat_ctrl = np.asarray(
        (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))),
        dtype=np.float64,
    )
    iga_part = ImplicitIGAContactPlan(flat_surf, flat_ctrl).prepare()
    z_disp = jnp.zeros_like(iga_part.rest_control_points)
    hist = IGAContactHistory(z_disp, z_disp)
    ev_jit = eqx.filter_jit(iga_part.evaluate)
    ev = ev_jit(z_disp, hist, z_disp, jnp.asarray(0.0, dtype=jnp.float64), None, None)
    assert bool(ev.admissible)

    # Move u=1 edge by dx = -4.0 so a1(s) = (1 - 4s, 0, 0) folds to zero area at s = 0.25
    # and re-expands to positive area at s = 0.5 (area=1) and s = 1.0 (area=3).
    delta_fold = jnp.asarray(
        (((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), ((-4.0, 0.0, 0.0), (-4.0, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    lim_jit = eqx.filter_jit(iga_part.step_limit)
    lim = lim_jit(
        z_disp, delta_fold, z_disp, jnp.asarray(0.0, dtype=jnp.float64), None, None
    )
    assert bool(lim.successful) and bool(lim.conservative)
    assert lim.guarantee.level == ContactGuaranteeLevel.ENCLOSURE_CONSERVATIVE
    assert 0.20 < float(lim.maximum_step) < 0.25


@pytest.mark.strict_jax
def test_particle_physical_rejects_stalled_backtrack_and_supports_ift_grad() -> None:
    """Particle-physical Newton never fabricates SUCCESS via alpha-backtracking and
    supports exact IFT reverse-mode AD with fully-implicit friction and NURBS friction."""
    # 1. Stalled residual where merit CANNOT decrease: line-search alpha shrink must FAIL,
    # never fabricate SUCCESS via small cand_phys = alpha * ||dq||.
    space = phx.linalg.ArraySpace((2, 2), dtype=jnp.float64)

    def stalled_eval(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt_v: Array | None,
        args: Any,
    ) -> ContactParticipantEvaluation:
        del hist, acc, time, dt_v, args
        # Minimum of ||r(q)||^2 is strictly positive (r = [1 + q^2]) at q = 0!
        # Any step away from q = 0 INCREASES merit ||r||^2, while ||r(0)|| = 2 >> tol.
        res = jnp.ones_like(q) + q * q
        ok = jnp.all(jnp.isfinite(res))
        return ContactParticipantEvaluation(
            res,
            jnp.zeros_like(q),
            None,
            ok,
            ok,
            ok,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(jnp.inf, dtype=q.dtype),
            jnp.asarray(1.0, dtype=q.dtype),
            jnp.asarray(0, dtype=jnp.int32),
            {},
        )

    def stalled_jvp(
        q: Array,
        dq: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt_v: Array | None,
        args: Any,
    ) -> Array:
        del q, hist, acc, time, dt_v, args
        # Constant positive Jacobian so Newton computes non-zero dq = -r(0) = -1,
        # which increases merit ||1 + (alpha*dq)^2||^2 at every alpha > 0!
        return dq

    stalled_part = make_implicit_contact_participant(
        space, stalled_eval, stalled_jvp, _particle_limit, participant_id="stalled"
    )
    geom_a = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                jnp.asarray((0, 1), dtype=jnp.int64),
                ambient_dimension=2,
                edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
                body_ids=0,
            ),
            jnp.asarray(((-0.4, 0.5), (0.4, 0.5)), dtype=jnp.float64),
            selection_collision_operator(space, jnp.asarray((0, 1), dtype=jnp.int32)),
        )
    )
    geom_b = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                jnp.asarray((2, 3), dtype=jnp.int64),
                ambient_dimension=2,
                edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
                body_ids=1,
            ),
            jnp.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=jnp.float64),
            selection_collision_operator(space, jnp.asarray((0, 1), dtype=jnp.int32)),
        )
    )
    scene_s = ContactParticipantScene((geom_a, geom_b))
    z2 = jnp.zeros((2, 2), dtype=jnp.float64)
    contact_s = phx.applications.contact.ConvergentContactPotentialPlan(
        0.05, 10.0
    ).prepare(scene_s, rest_positions=scene_s.positions((z2, z2)))
    search_s = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=8,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.05,
        envelope_radius=0.3,
    )
    plan_stalled = MonolithicContactPlan(
        (stalled_part,),
        scene_s,
        contact_s,
        search_s,
        phx.discretization.InclusionCCDPlan(),
        geometry_owner_indices=(0, None),
        fixed_geometry_states=(None, z2),
        policy=ContactSolvePolicy(
            merit="residual",
            convergence_norm="particle-physical",
            reference_velocity=1.0,
            physical_step_tolerance=1.0e-3,
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1.0e-9, relative_residual=1.0e-9, maximum_steps=4
            ),
        ),
    )
    st_s = initialize_monolithic_contact_state(plan_stalled, (z2,), (z2,))
    res_s = solve_monolithic_contact_step(
        prepare_monolithic_contact_step(plan_stalled, st_s, 0.01)
    )
    assert not bool(res_s.accepted)
    assert int(res_s.nonlinear.diagnostics.accepted_steps) == 0

    # 2. particle-physical + fully-implicit friction supports exact reverse-mode AD via IFT!
    base_plan, base_state, base_args, tangent, _ = _incline_monolithic_case(
        mu=0.2, theta=0.45, coupling="fully-implicit"
    )
    plan_pp_fi = MonolithicContactPlan(
        base_plan.participants,
        base_plan.contact_scene,
        base_plan.contact,
        base_plan.search,
        base_plan.ccd,
        geometry_owner_indices=base_plan.geometry_owner_indices,
        fixed_geometry_states=base_plan.fixed_geometry_states,
        friction=base_plan.friction,
        policy=ContactSolvePolicy(
            merit="residual",
            friction_coupling="fully-implicit",
            convergence_norm="particle-physical",
            reference_velocity=1.0,
            physical_step_tolerance=1.0e-10,
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1.0e-11, relative_residual=1.0e-12
            ),
        ),
    )
    state_pp = initialize_monolithic_contact_state(
        plan_pp_fi, base_state.coordinates, base_state.histories
    )
    dt = 2.0e-3

    def loss_pp(mu_val: Array) -> Array:
        step_args = dict(base_args)
        step_args["friction_coefficient"] = mu_val
        res = solve_monolithic_contact_step(
            prepare_monolithic_contact_step(plan_pp_fi, state_pp, dt, args=step_args)
        )
        return jnp.sum(res.commit().coordinates[0] @ tangent)

    mu0 = jnp.asarray(0.2, dtype=jnp.float64)
    ad_grad = float(jax.grad(loss_pp)(mu0))
    eps = 1.0e-5
    fd_grad = float((loss_pp(mu0 + eps) - loss_pp(mu0 - eps)) / (2.0 * eps))
    assert np.isfinite(ad_grad)
    assert abs(ad_grad - fd_grad) / max(abs(fd_grad), 1.0e-12) < 1.0e-4

    # 3. Direct NURBS friction with plan.friction=None supports reverse-mode AD via IFT!
    nurbs_surf = NURBSSurfaceGeometry(
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64),
        degree_u=1,
        degree_v=1,
        weights=np.ones((2, 2), dtype=np.float64),
    )
    nurbs_ctrl = jnp.asarray(
        (((-1.0, -1.0, 0.0), (-1.0, 1.0, 0.0)), ((1.0, -1.0, 0.0), (1.0, 1.0, 0.0))),
        dtype=jnp.float64,
    )
    pt_space = phx.linalg.ArraySpace((1, 3), dtype=jnp.float64)

    def pt_eval(
        q: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt_v: Array | None,
        args: Any,
    ) -> ContactParticipantEvaluation:
        del time, args
        dt_eff = jnp.asarray(0.01, dtype=q.dtype) if dt_v is None else dt_v
        pred = acc + dt_eff * hist
        res = (q - pred) / (dt_eff * dt_eff) - jnp.asarray(
            ((1.0, 0.0, -5.0),), dtype=q.dtype
        )
        ok = jnp.all(jnp.isfinite(res))
        return ContactParticipantEvaluation(
            res,
            (q - acc) / dt_eff,
            None,
            ok,
            ok,
            ok,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(jnp.inf, dtype=q.dtype),
            dt_eff,
            jnp.asarray(0, dtype=jnp.int32),
            {},
        )

    def pt_jvp(
        q: Array,
        dq: Array,
        hist: Array,
        acc: Array,
        time: Array,
        dt_v: Array | None,
        args: Any,
    ) -> Array:
        return jax.jvp(
            lambda x: pt_eval(x, hist, acc, time, dt_v, args).residual, (q,), (dq,)
        )[1]

    pt_part = make_implicit_contact_participant(
        pt_space, pt_eval, pt_jvp, _particle_limit, participant_id="nurbs-slider"
    )
    pt_geom = LinearContactParticipant(
        PreparedCollisionSurface(
            CollisionSurfacePlan(
                jnp.asarray((0,), dtype=jnp.int64),
                ambient_dimension=3,
                body_ids=0,
                allow_isolated_vertices=True,
            ),
            jnp.asarray(((0.0, 0.0, 0.04),), dtype=jnp.float64),
            selection_collision_operator(pt_space, jnp.asarray((0,), dtype=jnp.int32)),
        )
    )
    scene_n = ContactParticipantScene((pt_geom,))
    z3 = jnp.zeros((1, 3), dtype=jnp.float64)
    contact_n = phx.applications.contact.ConvergentContactPotentialPlan(
        0.05, 50.0
    ).prepare(scene_n, rest_positions=scene_n.positions((z3,)))
    search_n = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=0,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.05,
        envelope_radius=0.5,
    )
    nurbs_binding = DirectNURBSContactBinding(
        nurbs_surf,
        0,
        activation_distance=0.1,
        stiffness=200.0,
        friction_coefficient=0.25,
        velocity_threshold=1.0e-3,
        fixed_control_points=nurbs_ctrl,
    )
    plan_n = MonolithicContactPlan(
        (pt_part,),
        scene_n,
        contact_n,
        search_n,
        phx.discretization.InclusionCCDPlan(),
        geometry_owner_indices=(0,),
        fixed_geometry_states=(None,),
        friction=None,
        nurbs_contacts=(nurbs_binding,),
        policy=ContactSolvePolicy(
            merit="residual",
            termination=phx.nonlinear.NonlinearTermination(
                absolute_residual=1.0e-11, relative_residual=1.0e-12
            ),
        ),
    )
    st_n = initialize_monolithic_contact_state(
        plan_n, (z3,), (jnp.asarray(((0.5, 0.0, 0.0),), dtype=jnp.float64),)
    )

    def loss_nurbs(mu_val: Array) -> Array:
        res_n = solve_monolithic_contact_step(
            prepare_monolithic_contact_step(
                plan_n, st_n, 0.01, args={"friction_coefficient": mu_val}
            )
        )
        return res_n.commit().coordinates[0][0, 0]

    mu_n0 = jnp.asarray(0.25, dtype=jnp.float64)
    ad_n = float(jax.grad(loss_nurbs)(mu_n0))
    fd_n = float((loss_nurbs(mu_n0 + eps) - loss_nurbs(mu_n0 - eps)) / (2.0 * eps))
    assert np.isfinite(ad_n)
    assert abs(ad_n) > 1.0e-6
    assert abs(ad_n - fd_n) / abs(fd_n) < 1.0e-4
