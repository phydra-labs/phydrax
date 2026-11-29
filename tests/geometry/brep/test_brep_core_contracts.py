#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Contract tests for B-Rep core, SSI, Boolean, projection, measure, and sketch invariants."""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._meshcore import meshcore_available
from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep import (
    boolean_brep,
    brep_box,
    brep_cylinder,
    brep_mass_properties,
    BRepAffinePlacement,
    BRepAssemblyDefinition,
    BRepAssemblyGraph,
    BRepAssemblyUse,
    BRepBooleanFailure,
    BRepBooleanPolicy,
    BRepGeometry,
    BRepModel,
    BRepProjectionStatus,
    BRepTessellationPolicy,
    prepare_brep_projection,
)
from phydrax.geometry.brep._boolean_arrangement import Arc, Arrangement
from phydrax.geometry.brep._boolean_cells import FaceArrangementCells
from phydrax.geometry.brep._boolean_core import BRepBooleanPolicy as _CorePolicy
from phydrax.geometry.brep._boolean_full_overlay import _discover_all_source_pairs
from phydrax.geometry.brep._boolean_material import _verify_branch_graph
from phydrax.geometry.brep._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from phydrax.geometry.brep._conic_gaps import native_face_gap_squared
from phydrax.geometry.brep._intersection import (
    intersect_surface_regions,
    SurfaceIntersectionResult,
)
from phydrax.geometry.brep._intersection_curve import (
    IntersectionCurve,
    IntersectionPCurve,
    SurfaceRegion,
)
from phydrax.geometry.brep._intersection_kernel import (
    approximate_inverses,
    krawczyk,
)
from phydrax.geometry.brep._native_ssi import (
    _restricted_branch_region,
    fit_intersection_branches,
    intersect_surfaces_native,
)
from phydrax.geometry.brep._patches import (
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    CylinderPatch,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from phydrax.geometry.brep._root_bindings import (
    _exact_cylinder_patch_box,
    _exact_line_revolution_box,
    _patch_box,
)
from phydrax.geometry.design._sketch import Parallel, Perpendicular


_CONTRACT = SpatialCoordinateContract.si()


def _sphere_tilted_plane_curve() -> IntersectionCurve:
    sphere = SpherePatch(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        1.0,
    )
    plane = PlanePatch((0.0, 0.0, 0.3), (1.0, 0.0, 0.0), (0.0, 1.0, 0.5))
    first = SurfaceRegion(
        sphere, np.asarray(((0.0, -1.2), (math.tau, 1.2)), dtype=np.float64)
    )
    second = SurfaceRegion(
        plane, np.asarray(((-2.0, -2.0), (2.0, 2.0)), dtype=np.float64)
    )
    result = intersect_surface_regions(first, second)
    assert result.complete and len(result.curves) == 1
    return result.curves[0]


# ---------------------------------------------------------------------------
# 1. _intersection_curve.py: 2nd-order AD and JAX tracing without host sync
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not meshcore_available(), reason="meshcore unavailable")
def test_intersection_curve_second_order_ad_matches_finite_differences() -> None:
    curve = _sphere_tilted_plane_curve()
    t0 = jnp.asarray(0.5, dtype=jnp.float64)
    eps = 1.0e-6

    # Dynamic path (IntersectionCurve.evaluate -> _solve_chart_free_dynamic)
    def scalar_t_dyn(t: Array) -> Array:
        return curve.evaluate_coupled(t).first_parameters[1]

    g_t_dyn = jax.grad(scalar_t_dyn)
    d2_t_jacfwd = float(jax.jacfwd(jax.jacfwd(scalar_t_dyn))(t0))
    d2_t_grad = float(jax.grad(g_t_dyn)(t0))
    d2_t_hess = float(jax.hessian(scalar_t_dyn)(t0))
    d2_t_fd = float((g_t_dyn(t0 + eps) - g_t_dyn(t0 - eps)) / (2.0 * eps))
    np.testing.assert_allclose(d2_t_jacfwd, d2_t_fd, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(d2_t_grad, d2_t_fd, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(d2_t_hess, d2_t_fd, rtol=1.0e-6, atol=1.0e-9)

    def scalar_r_dyn(radius: Array) -> Array:
        perturbed = eqx.tree_at(lambda c: c.first.patch.radius, curve, radius)
        return perturbed.evaluate_coupled(t0).first_parameters[1]

    r0 = jnp.asarray(1.0, dtype=jnp.float64)
    g_r_dyn = jax.grad(scalar_r_dyn)
    d2_r_jacfwd = float(jax.jacfwd(jax.jacfwd(scalar_r_dyn))(r0))
    d2_r_grad = float(jax.grad(g_r_dyn)(r0))
    d2_r_hess = float(jax.hessian(scalar_r_dyn)(r0))
    d2_r_fd = float((g_r_dyn(r0 + eps) - g_r_dyn(r0 - eps)) / (2.0 * eps))
    np.testing.assert_allclose(d2_r_jacfwd, d2_r_fd, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(d2_r_grad, d2_r_fd, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(d2_r_hess, d2_r_fd, rtol=1.0e-6, atol=1.0e-9)

    # Static path (single-chart IntersectionPCurve -> _solve_chart_free_static)
    pcurve = IntersectionPCurve(curve, "first", first=0.0, last=1.0)

    def scalar_t_static(t: Array) -> Array:
        return pcurve.evaluate(t)[1]

    d2_st_jacfwd = float(jax.jacfwd(jax.jacfwd(scalar_t_static))(t0))
    d2_st_grad = float(jax.grad(jax.grad(scalar_t_static))(t0))
    np.testing.assert_allclose(d2_st_jacfwd, d2_t_fd, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(d2_st_grad, d2_t_fd, rtol=1.0e-6, atol=1.0e-9)

    def scalar_r_static(radius: Array) -> Array:
        perturbed = eqx.tree_at(lambda pc: pc.curve.first.patch.radius, pcurve, radius)
        return perturbed.evaluate(t0)[1]

    d2_sr_jacfwd = float(jax.jacfwd(jax.jacfwd(scalar_r_static))(r0))
    d2_sr_grad = float(jax.grad(jax.grad(scalar_r_static))(r0))
    np.testing.assert_allclose(d2_sr_jacfwd, d2_r_fd, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(d2_sr_grad, d2_r_fd, rtol=1.0e-6, atol=1.0e-9)


@pytest.mark.skipif(not meshcore_available(), reason="meshcore unavailable")
def test_intersection_pcurve_evaluate_traced_under_jit_vmap_jacfwd() -> None:
    curve = _sphere_tilted_plane_curve()
    pcurve = IntersectionPCurve(curve, "first", first=0.0, last=1.0)
    t0 = jnp.asarray(0.5, dtype=jnp.float64)

    jitted = jax.jit(lambda pc, t: pc.evaluate(t))(pcurve, t0)
    direct = pcurve.evaluate(t0)
    np.testing.assert_allclose(jitted, direct, rtol=0.0, atol=1.0e-13)

    ts = jnp.asarray((0.2, 0.5, 0.8), dtype=jnp.float64)
    vmapped = jax.jit(lambda pc, arr: jax.vmap(pc.evaluate)(arr))(pcurve, ts)
    np.testing.assert_allclose(vmapped, pcurve.evaluate(ts), rtol=0.0, atol=1.0e-13)

    jac = jax.jit(lambda pc, t: jax.jacfwd(pc.evaluate)(t))(pcurve, t0)
    assert np.all(np.isfinite(np.asarray(jac)))


# ---------------------------------------------------------------------------
# 2. _certified_approximation.py: policy validation and within_policy
# ---------------------------------------------------------------------------


def test_certified_approximation_policy_validation_and_within_policy() -> None:
    with pytest.raises(TypeError):
        CertifiedApproximationPolicy(position_tolerance=True)
    with pytest.raises(TypeError):
        CertifiedApproximationPolicy(position_tolerance=False)
    with pytest.raises(TypeError):
        CertifiedApproximationPolicy(position_tolerance="1e-6")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        CertifiedApproximationPolicy(angular_tolerance=True)
    with pytest.raises(ValueError, match="less than pi"):
        CertifiedApproximationPolicy(angular_tolerance=math.pi)
    with pytest.raises(ValueError, match="less than pi"):
        CertifiedApproximationPolicy(angular_tolerance=100.0)

    ev = CertifiedApproximationEvidence(
        status="certified",
        operation="test-approx",
        source_revisions=("rev0",),
        target_revision="rev1",
        policy_id="pol",
        position_bound=1.0e-7,
        angular_bound=1.0e-5,
        curvature_bound=None,
        minimum_jacobian_lower_bound=0.5,
        regularity_certified=True,
        non_self_intersection_certified=False,
        differentiable_fixed_topology=True,
    )
    # exact_only refuses nonzero error
    assert not ev.within_policy(CertifiedApproximationPolicy(mode="exact_only"))
    # G2 with curvature_tolerance=None still requires curvature_bound
    assert not ev.within_policy(
        CertifiedApproximationPolicy(required_continuity="G2", curvature_tolerance=None)
    )
    # G1 with explicit curvature_tolerance requires curvature_bound <= tol
    assert not ev.within_policy(
        CertifiedApproximationPolicy(required_continuity="G1", curvature_tolerance=1.0e-3)
    )
    # require_non_self_intersection_proof enforces non_self_intersection_certified
    assert not ev.within_policy(
        CertifiedApproximationPolicy(require_non_self_intersection_proof=True)
    )
    assert ev.within_policy(CertifiedApproximationPolicy())

    ev_g2 = CertifiedApproximationEvidence(
        status="certified",
        operation="test-approx",
        source_revisions=("rev0",),
        target_revision="rev1",
        policy_id="pol",
        position_bound=1.0e-7,
        angular_bound=1.0e-5,
        curvature_bound=1.0e-4,
        minimum_jacobian_lower_bound=0.5,
        regularity_certified=True,
        non_self_intersection_certified=True,
        differentiable_fixed_topology=True,
    )
    assert ev_g2.within_policy(
        CertifiedApproximationPolicy(
            required_continuity="G2",
            curvature_tolerance=1.0e-3,
            require_non_self_intersection_proof=True,
        )
    )


# ---------------------------------------------------------------------------
# 3. _native_ssi.py: exact coeff bounds, parabolic, coincidence, empty, fit policy
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not meshcore_available(), reason="meshcore unavailable")
def test_native_ssi_coaxial_distinct_exact_radii_not_coincident() -> None:
    r1 = Fraction(1, 3)
    r2 = Fraction(1, 3) + Fraction(1, 10**25)
    assert float(r1) == float(r2)
    cyl1 = CylinderPatch(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        float(r1),
        radius_exact=r1,
    )
    cyl2 = CylinderPatch(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        float(r2),
        radius_exact=r2,
    )
    box = np.asarray(((0.0, 0.0), (2.0, 2.0)), dtype=np.float64)
    res = intersect_surfaces_native(SurfaceRegion(cyl1, box), SurfaceRegion(cyl2, box))
    assert res is not None
    assert res.coincident == ()


@pytest.mark.skipif(not meshcore_available(), reason="meshcore unavailable")
def test_native_ssi_coincident_clips_axial_extents_and_rejects_partial_bspline() -> None:
    # Identical cylinders on [0, 2] and [1, 3] clip to axial range [1, 2]
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    r1 = SurfaceRegion(cyl, np.asarray(((0.0, 0.0), (2.0, 2.0)), dtype=np.float64))
    r2 = SurfaceRegion(cyl, np.asarray(((0.0, 1.0), (2.0, 3.0)), dtype=np.float64))
    res = intersect_surfaces_native(r1, r2)
    assert res is not None
    assert res.complete and len(res.coincident) == 1
    lo = np.asarray(res.coincident[0].cell_lower, dtype=np.float64)[0]
    hi = np.asarray(res.coincident[0].cell_upper, dtype=np.float64)[0]
    np.testing.assert_allclose((lo[1], hi[1]), (1.0, 2.0), rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose((lo[3], hi[3]), (1.0, 2.0), rtol=0.0, atol=1.0e-12)

    # Degree-1 B-splines identical on [0.15, 0.85] x [0, 1] and diverging at u=0,1
    u_knots = np.asarray((0.0, 0.0, 0.15, 0.85, 1.0, 1.0), dtype=np.float64)
    v_knots = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    u_vals = (0.0, 0.15, 0.85, 1.0)
    ctrl_a = np.asarray(
        [[[u, v, 0.0] for v in (0.0, 1.0)] for u in u_vals], dtype=np.float64
    )
    ctrl_b = np.asarray(
        [[[u, v, 0.5 if u in (0.0, 1.0) else 0.0] for v in (0.0, 1.0)] for u in u_vals],
        dtype=np.float64,
    )
    weights = np.ones((4, 2), dtype=np.float64)
    bsp_a = BSplineSurfacePatch(ctrl_a, weights, u_knots, v_knots, 1, 1)
    bsp_b = BSplineSurfacePatch(ctrl_b, weights, u_knots, v_knots, 1, 1)
    unit = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    res_partial = intersect_surfaces_native(
        SurfaceRegion(bsp_a, unit), SurfaceRegion(bsp_b, unit)
    )
    assert res_partial is not None
    assert not (res_partial.complete and res_partial.coincident)


@pytest.mark.skipif(not meshcore_available(), reason="meshcore unavailable")
def test_native_ssi_parabolic_tangency_no_deflated_curve_and_failed_march_not_empty() -> (
    None
):
    cyl_tan = CylinderPatch(
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    plane_y0 = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    box = np.asarray(((-1.0, -1.0), (1.0, 1.0)), dtype=np.float64)
    res_parab = intersect_surfaces_native(
        SurfaceRegion(cyl_tan, box), SurfaceRegion(plane_y0, box)
    )
    assert res_parab is not None
    # Must NOT emit an undeflated IntersectionCurve with a deflated preconditioner
    assert res_parab.curves == ()
    assert len(res_parab.unresolved) >= 1

    # Perpendicular planes with tiny step budget must not certify empty
    p1 = SurfaceRegion(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        np.asarray(((0.0, -1.0), (10.0, 1.0)), dtype=np.float64),
    )
    p2 = SurfaceRegion(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        np.asarray(((-1.0, -1.0), (11.0, 1.0)), dtype=np.float64),
    )
    res_budget = intersect_surfaces_native(p1, p2, step_size=0.05, max_steps=2)
    assert res_budget is not None
    assert not (
        res_budget.complete and res_budget.curves == () and res_budget.unresolved == ()
    )


@pytest.mark.skipif(not meshcore_available(), reason="meshcore unavailable")
def test_native_ssi_fit_intersection_branches_enforces_policy() -> None:
    torus = TorusPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.5
    )
    plane = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.1), (0.0, 1.0, 0.0))
    r1 = SurfaceRegion(
        torus, np.asarray(((-math.pi, -math.pi), (math.pi, math.pi)), dtype=np.float64)
    )
    r2 = SurfaceRegion(plane, np.asarray(((-4.0, -4.0), (4.0, 4.0)), dtype=np.float64))
    strict = CertifiedApproximationPolicy(
        required_continuity="G2",
        curvature_tolerance=1.0e-6,
        max_degree=2,
        max_spans=2,
        require_regularity_proof=True,
    )
    fitted = fit_intersection_branches(
        r1, r2, approximation_policy=strict, step_size=0.25
    )
    assert len(fitted) == 2
    for item in fitted:
        assert item.evidence.status == "unresolved"
        assert not item.evidence.within_policy(strict)

    # Coincident regions must raise rather than return () indistinguishable from empty
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    cbox = np.asarray(((0.0, 0.0), (2.0, 2.0)), dtype=np.float64)
    with pytest.raises(ValueError, match="Coincident"):
        fit_intersection_branches(
            SurfaceRegion(cyl, cbox),
            SurfaceRegion(cyl, cbox),
            approximation_policy=CertifiedApproximationPolicy(),
        )


def test_restricted_branch_region_clamps_within_domain_and_period() -> None:
    plane = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    orig = SurfaceRegion(plane, np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64))
    starts = np.asarray(((0.0, 0.0, 0.0, 0.0),), dtype=np.float64)
    ends = np.asarray(((1.0, 1.0, 0.0, 0.0),), dtype=np.float64)
    restricted = _restricted_branch_region(orig, starts, ends, 0)
    assert restricted.lower[0] >= 0.0 and restricted.upper[0] <= 1.0
    assert restricted.lower[1] >= 0.0 and restricted.upper[1] <= 1.0

    cyl = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0
    )
    cyl_orig = SurfaceRegion(
        cyl, np.asarray(((0.0, -1.0), (math.tau, 1.0)), dtype=np.float64)
    )
    starts_c = np.asarray(((0.0, -1.0, 0.0, 0.0),), dtype=np.float64)
    ends_c = np.asarray(((math.tau - 1.0e-12, 1.0, 0.0, 0.0),), dtype=np.float64)
    restricted_c = _restricted_branch_region(cyl_orig, starts_c, ends_c, 0)
    assert restricted_c.upper[0] - restricted_c.lower[0] <= math.tau


# ---------------------------------------------------------------------------
# 4. _boolean_material.py: universal atom coverage in _verify_branch_graph
# ---------------------------------------------------------------------------


def test_verify_branch_graph_requires_all_retained_atoms_covered() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    state = Arrangement(
        (box, box),
        "union",
        _CorePolicy(),
        (prepare_brep_projection(box), prepare_brep_projection(box)),
    )
    plane_a = SurfaceRegion(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
    )
    plane_b = SurfaceRegion(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
    )
    inter = intersect_surface_regions(plane_a, plane_b)
    assert inter.complete and len(inter.curves) == 1
    curve = inter.curves[0]

    owner_a = (0, 0)
    owner_b = (1, 0)
    arc_token = "branch:test:0"
    p_first = curve.p_curve("first")
    p_second = curve.p_curve("second")
    arc_a = Arc(
        token=arc_token,
        owner=owner_a,
        trim=p_first,
        curve=curve,
        pcurve=p_first,
        offset=0.0,
        scale=1.0,
        first_node="n0",
        last_node="n2",
        first_vertex="v0",
        last_vertex="v2",
        source_edge=None,
        branch=curve,
    )
    arc_b = Arc(
        token="branch:test:1",
        owner=owner_b,
        trim=p_second,
        curve=curve,
        pcurve=p_second,
        offset=0.0,
        scale=1.0,
        first_node="n0",
        last_node="n1",
        first_vertex="v0",
        last_vertex="v1",
        source_edge=None,
        branch=curve,
    )
    state.arcs[owner_a] = [arc_a]
    state.arcs[owner_b] = [arc_b]

    atom1 = f"{arc_token}:atom:0:1"
    atom2 = f"{arc_token}:atom:1:2"
    # Only atom1 is covered; atom2 is omitted!
    partial_graph_a = FaceArrangementCells(
        owner=owner_a,
        cells=(),
        covered_halfedges=((atom1, "n0", "n1", 1),),
        excluded_cycles=(),
        covered_roots=(),
        unresolved_roots=(),
        unresolved_cells=(),
        complete=True,
        quotient_sources={},
        overlay_sources={},
        intersection_roots={},
        branch_owners={},
        parent_tokens={atom1: arc_token, atom2: arc_token},
    )
    full_graph_b = FaceArrangementCells(
        owner=owner_b,
        cells=(),
        covered_halfedges=(("branch:test:1", "n0", "n1", 1),),
        excluded_cycles=(),
        covered_roots=(),
        unresolved_roots=(),
        unresolved_cells=(),
        complete=True,
        quotient_sources={},
        overlay_sources={},
        intersection_roots={},
        branch_owners={},
        parent_tokens={"branch:test:1": "branch:test:1"},
    )
    with pytest.raises(BRepBooleanFailure, match="omitted branch"):
        _verify_branch_graph(
            state,
            (owner_a, owner_b),
            {owner_a: partial_graph_a, owner_b: full_graph_b},
            inter,
        )

    # Covering both atoms succeeds
    full_graph_a = FaceArrangementCells(
        owner=owner_a,
        cells=(),
        covered_halfedges=((atom1, "n0", "n1", 1), (atom2, "n1", "n2", 1)),
        excluded_cycles=(),
        covered_roots=(),
        unresolved_roots=(),
        unresolved_cells=(),
        complete=True,
        quotient_sources={},
        overlay_sources={},
        intersection_roots={},
        branch_owners={},
        parent_tokens={atom1: arc_token, atom2: arc_token},
    )
    _verify_branch_graph(
        state,
        (owner_a, owner_b),
        {owner_a: full_graph_a, owner_b: full_graph_b},
        inter,
    )


# ---------------------------------------------------------------------------
# 5. _boolean_full_overlay.py, _intersection_kernel.py, _boolean.py
# ---------------------------------------------------------------------------


def test_intersection_kernel_meshcore_guard_zero_dim_and_infinite_bounds() -> None:
    zero_dim = np.zeros((3, 0, 0), dtype=np.float64)
    inv0 = approximate_inverses(zero_dim)
    assert inv0.shape == (3, 0, 0)

    mats = np.asarray([[[2.0, 0.0], [0.0, 4.0]]], dtype=np.float64)
    with patch("phydrax._meshcore.meshcore_available", return_value=False):
        inv = approximate_inverses(mats)
    np.testing.assert_allclose(inv, [[[0.5, 0.0], [0.0, 0.25]]], atol=1.0e-12)

    class _DummyEval:
        def evaluate(
            self, lower: np.ndarray, upper: np.ndarray, /
        ) -> tuple[np.ndarray, np.ndarray]:
            return lower, upper

    class _DummyKrawczyk:
        value = _DummyEval()
        jacobian = _DummyEval()

        def point_jacobians(self, points: np.ndarray, /) -> np.ndarray:
            return np.eye(points.shape[1], dtype=np.float64)[None]

    with pytest.raises(ValueError, match="finite"):
        krawczyk(
            _DummyKrawczyk(),
            np.asarray([[-np.inf, 0.0]], dtype=np.float64),
            np.asarray([[np.inf, 1.0]], dtype=np.float64),
        )


def test_boolean_full_overlay_broad_phase_handles_infinite_bboxes_and_no_meshcore() -> (
    None
):
    box_a = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    box_b = brep_box((2.0, 0.0, 0.0), (3.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    state = Arrangement(
        (box_a, box_b),
        "union",
        _CorePolicy(),
        (prepare_brep_projection(box_a), prepare_brep_projection(box_b)),
    )
    for operand, model in enumerate((box_a, box_b)):
        for face in range(model.topology.num_faces):
            state.arcs[(operand, face)] = []

    orig_bb = PlanePatch.bounding_box
    first_patch = box_a.patches[0]

    def fake_bb(self: PlanePatch, box: np.ndarray, /) -> np.ndarray:
        if self is first_patch:
            return np.asarray(
                ((-np.inf, -1.0, -1.0), (np.inf, 1.0, 1.0)), dtype=np.float64
            )
        return orig_bb(self, box)

    with (
        patch.object(PlanePatch, "bounding_box", fake_bb),
        patch(
            "phydrax.geometry.brep._boolean_full_overlay.prepare_coincident_face_overlay",
            return_value=None,
        ),
        patch(
            "phydrax.geometry.brep._boolean_full_overlay._represented_source_adjacency",
            return_value=False,
        ),
        patch(
            "phydrax.geometry.brep._boolean_full_overlay.intersect_surface_regions",
            return_value=SurfaceIntersectionResult(),
        ),
    ):
        discovery = _discover_all_source_pairs(state)
    # Face (0, 0) has [-inf, +inf] on X and [-1, 1] on Y, Z, so it overlaps all 6 faces of box_b!
    pairs_with_inf = [
        p for p in discovery.surface_results if (0, 0) in p and p[1][0] == 1
    ]
    assert len(pairs_with_inf) == 6

    # Also verify fallback works when meshcore_available() is False
    with (
        patch("phydrax._meshcore.meshcore_available", return_value=False),
        patch(
            "phydrax.geometry.brep._boolean_full_overlay.prepare_coincident_face_overlay",
            return_value=None,
        ),
        patch(
            "phydrax.geometry.brep._boolean_full_overlay._represented_source_adjacency",
            return_value=False,
        ),
        patch(
            "phydrax.geometry.brep._boolean_full_overlay.intersect_surface_regions",
            return_value=SurfaceIntersectionResult(),
        ),
    ):
        discovery_fallback = _discover_all_source_pairs(state)
    assert isinstance(discovery_fallback.surface_results, Mapping)
    assert len(discovery_fallback.surface_results) > 0


def test_boolean_coincident_respects_tessellation_and_empty_operand_with_translation() -> (
    None
):
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    tess_a = BRepTessellationPolicy(linear_deflection=0.2, angular_deflection=0.5)
    tess_b = BRepTessellationPolicy(linear_deflection=0.05, angular_deflection=0.25)

    # Source-only box union self with tessellation policy must produce tessellation
    res_tess = boolean_brep(
        box, box, "union", policy=BRepBooleanPolicy(tessellation=tess_a)
    )
    assert res_tess.model.tessellation is not None
    assert res_tess.model.tessellation.policy_id == tess_a.policy_id

    # Pre-tessellated box union self with tessellation=None MUST NOT keep stale tessellation
    res_none = boolean_brep(
        res_tess.model,
        res_tess.model,
        "intersection",
        policy=BRepBooleanPolicy(tessellation=None),
    )
    assert res_none.model.tessellation is None

    # Pre-tessellated box union self with a DIFFERENT policy MUST realize under new policy
    res_changed = boolean_brep(
        res_tess.model,
        res_tess.model,
        "union",
        policy=BRepBooleanPolicy(tessellation=tess_b),
    )
    assert res_changed.model.tessellation is not None
    assert res_changed.model.tessellation.policy_id == tess_b.policy_id

    # Empty B-Rep union translated box succeeds with valid lineage
    empty = boolean_brep(box, box, "difference").model
    assert empty.topology.num_solids == 0
    translation = BRepAffinePlacement.from_matrix(
        ((1, 0, 0, 5), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    )
    graph = BRepAssemblyGraph(
        roots=(BRepAssemblyUse("moved", placement=translation, solid_index=0),),
        definitions=(),
        solid_count=1,
    )
    src = box.geometry
    translated_geom = BRepGeometry(
        vertex_points=src.vertex_points,
        vertex_exact_points=src.vertex_exact_points,
        vertex_roots=src.vertex_roots,
        edge_endpoint_roots=src.edge_endpoint_roots,
        coedge_endpoint_roots=src.coedge_endpoint_roots,
        edge_vertex_gap_bounds=src.edge_vertex_gap_bounds,
        edge_face_gap_bounds=src.edge_face_gap_bounds,
        curves=src.curves,
        edge_curves=src.edge_curves,
        edge_ranges=src.edge_ranges,
        edge_vertices=src.edge_vertices,
        pcurves=src.pcurves,
        coedge_edges=src.coedge_edges,
        coedge_senses=src.coedge_senses,
        face_loops=src.face_loops,
        shell_faces=src.shell_faces,
        shell_orientations=src.shell_orientations,
        solid_shells=src.solid_shells,
        assembly_graph=graph,
    )
    translated_box = BRepModel(
        geometry=translated_geom,
        patches=box.patches,
        parameter_bounds=box.parameter_bounds,
        orientation=box.orientation,
        physical_tags=box.physical_tags,
        coordinate_contract=box.coordinate_contract,
        report=box.report,
        trim_domains=box.trim_domains,
    )
    for op, left, right, expect_solids in (
        ("union", empty, translated_box, 1),
        ("union", translated_box, empty, 1),
        ("difference", translated_box, empty, 1),
        ("difference", empty, translated_box, 0),
        ("intersection", empty, translated_box, 0),
        ("intersection", translated_box, empty, 0),
    ):
        res = boolean_brep(left, right, op, policy=BRepBooleanPolicy(tessellation=tess_a))
        assert res.model.topology.num_solids == expect_solids
        if expect_solids == 1:
            assert res.model.tessellation is not None
            assert len(res.association_graph.transaction.correspondences) > 0


# ---------------------------------------------------------------------------
# 6. _intersection.py: exact plane origin subtraction & rank check
# ---------------------------------------------------------------------------


def test_plane_intersection_exact_origin_subtraction_and_degenerate_normal() -> None:
    # Disjoint planes whose float64 origin difference loses 2^-55
    p_a = PlanePatch((1.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    p_b = PlanePatch((2.0**-55, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    box = np.asarray(((-2.0, -2.0), (2.0, 2.0)), dtype=np.float64)
    res_disjoint = intersect_surface_regions(
        SurfaceRegion(p_a, box), SurfaceRegion(p_b, box)
    )
    assert res_disjoint.complete
    assert res_disjoint.coincident == ()
    assert res_disjoint.curves == ()

    # Degenerate plane chart with zero normal must not certify empty separation
    deg = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    reg = PlanePatch((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    res_deg = intersect_surface_regions(SurfaceRegion(deg, box), SurfaceRegion(reg, box))
    assert not res_deg.complete
    assert len(res_deg.unresolved) >= 1


# ---------------------------------------------------------------------------
# 7. _projection.py: non-isometry placement & coincident ambiguity at X = 2^20
# ---------------------------------------------------------------------------


def test_projection_non_isometry_scale_no_spurious_positive_lower_bound() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    s = Fraction(1) + Fraction(1, 2**46)
    placement = BRepAffinePlacement.from_matrix(
        ((s, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    )
    src = box.geometry
    graph = BRepAssemblyGraph(
        roots=(BRepAssemblyUse("scaled", placement=placement, solid_index=0),),
        definitions=(),
        solid_count=1,
    )
    scaled_model = BRepModel(
        geometry=BRepGeometry(
            vertex_points=src.vertex_points,
            vertex_exact_points=src.vertex_exact_points,
            vertex_roots=src.vertex_roots,
            edge_endpoint_roots=src.edge_endpoint_roots,
            coedge_endpoint_roots=src.coedge_endpoint_roots,
            edge_vertex_gap_bounds=src.edge_vertex_gap_bounds,
            edge_face_gap_bounds=src.edge_face_gap_bounds,
            curves=src.curves,
            edge_curves=src.edge_curves,
            edge_ranges=src.edge_ranges,
            edge_vertices=src.edge_vertices,
            pcurves=src.pcurves,
            coedge_edges=src.coedge_edges,
            coedge_senses=src.coedge_senses,
            face_loops=src.face_loops,
            shell_faces=src.shell_faces,
            shell_orientations=src.shell_orientations,
            solid_shells=src.solid_shells,
            assembly_graph=graph,
        ),
        patches=box.patches,
        parameter_bounds=box.parameter_bounds,
        orientation=box.orientation,
        physical_tags=box.physical_tags,
        coordinate_contract=box.coordinate_contract,
        report=box.report,
        trim_domains=box.trim_domains,
    )
    proj = prepare_brep_projection(scaled_model)
    verts = np.asarray(src.vertex_points, dtype=np.float64)
    v_idx = int(np.flatnonzero(np.all(verts == np.asarray((1.0, 0.0, 0.0)), axis=1))[0])
    query = np.asarray(((float(s), 0.0, 0.0),), dtype=np.float64)
    res = proj.project(
        query,
        np.asarray((0,), dtype=np.int64),
        np.asarray((v_idx,), dtype=np.int64),
    )
    assert float(np.asarray(res.distance_lower_bounds)[0]) == 0.0
    assert int(np.asarray(res.status)[0]) == int(BRepProjectionStatus.UNRESOLVED)


def test_projection_coincident_occurrences_at_large_x_remain_ambiguous() -> None:
    x0 = float(2**20)
    box = brep_box((x0, 0.0, 0.0), (x0 + 1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    src = box.geometry
    graph = BRepAssemblyGraph(
        roots=(BRepAssemblyUse("pair", definition_id="dup"),),
        definitions=(
            BRepAssemblyDefinition(
                "dup",
                (
                    BRepAssemblyUse("a", solid_index=0),
                    BRepAssemblyUse("b", solid_index=0),
                ),
            ),
        ),
        solid_count=1,
    )
    dup_model = BRepModel(
        geometry=BRepGeometry(
            vertex_points=src.vertex_points,
            vertex_exact_points=src.vertex_exact_points,
            vertex_roots=src.vertex_roots,
            edge_endpoint_roots=src.edge_endpoint_roots,
            coedge_endpoint_roots=src.coedge_endpoint_roots,
            edge_vertex_gap_bounds=src.edge_vertex_gap_bounds,
            edge_face_gap_bounds=src.edge_face_gap_bounds,
            curves=src.curves,
            edge_curves=src.edge_curves,
            edge_ranges=src.edge_ranges,
            edge_vertices=src.edge_vertices,
            pcurves=src.pcurves,
            coedge_edges=src.coedge_edges,
            coedge_senses=src.coedge_senses,
            face_loops=src.face_loops,
            shell_faces=src.shell_faces,
            shell_orientations=src.shell_orientations,
            solid_shells=src.solid_shells,
            assembly_graph=graph,
        ),
        patches=box.patches,
        parameter_bounds=box.parameter_bounds,
        orientation=box.orientation,
        physical_tags=box.physical_tags,
        coordinate_contract=box.coordinate_contract,
        report=box.report,
        trim_domains=box.trim_domains,
    )
    proj = prepare_brep_projection(dup_model)
    verts = np.asarray(src.vertex_points, dtype=np.float64)
    v_idx = int(np.flatnonzero(np.all(verts == np.asarray((x0, 0.0, 0.0)), axis=1))[0])
    res = proj.project(
        np.asarray(((x0, 0.0, 0.0),), dtype=np.float64),
        np.asarray((0,), dtype=np.int64),
        np.asarray((v_idx,), dtype=np.int64),
    )
    assert int(np.asarray(res.status)[0]) == int(BRepProjectionStatus.AMBIGUOUS)


# ---------------------------------------------------------------------------
# 8. _measure.py: scaled failed volume enclosures & exact rational rtol check
# ---------------------------------------------------------------------------


def test_measure_scales_failed_enclosure_and_enforces_rational_rtol() -> None:
    # Radius-1 height-2 cylinder scaled by 2 on all axes (det = 8)
    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_CONTRACT)
    src_c = cyl.geometry
    scale2 = BRepAffinePlacement.from_matrix(
        ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 1))
    )
    scaled_cyl = BRepModel(
        geometry=BRepGeometry(
            vertex_points=src_c.vertex_points,
            vertex_exact_points=src_c.vertex_exact_points,
            vertex_roots=src_c.vertex_roots,
            edge_endpoint_roots=src_c.edge_endpoint_roots,
            coedge_endpoint_roots=src_c.coedge_endpoint_roots,
            edge_vertex_gap_bounds=src_c.edge_vertex_gap_bounds,
            edge_face_gap_bounds=src_c.edge_face_gap_bounds,
            curves=src_c.curves,
            edge_curves=src_c.edge_curves,
            edge_ranges=src_c.edge_ranges,
            edge_vertices=src_c.edge_vertices,
            pcurves=src_c.pcurves,
            coedge_edges=src_c.coedge_edges,
            coedge_senses=src_c.coedge_senses,
            face_loops=src_c.face_loops,
            shell_faces=src_c.shell_faces,
            shell_orientations=src_c.shell_orientations,
            solid_shells=src_c.solid_shells,
            assembly_graph=BRepAssemblyGraph(
                roots=(BRepAssemblyUse("s2", placement=scale2, solid_index=0),),
                definitions=(),
                solid_count=1,
            ),
        ),
        patches=cyl.patches,
        parameter_bounds=cyl.parameter_bounds,
        orientation=cyl.orientation,
        physical_tags=cyl.physical_tags,
        coordinate_contract=cyl.coordinate_contract,
        report=cyl.report,
        trim_domains=cyl.trim_domains,
    )
    mp_fail = brep_mass_properties(scaled_cyl, relative_tolerance=1.0e-17)
    assert mp_fail.status == ("unresolved",)
    enc = np.asarray(mp_fail.reached_enclosures, dtype=np.float64)[0]
    assert np.all(np.isfinite(enc))
    assert enc[0] <= 16.0 * math.pi <= enc[1]

    # Unit box with exact one-axis scale 1/3 cannot certify at rtol=1e-20
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    src_b = box.geometry
    scale_third = BRepAffinePlacement.from_matrix(
        ((Fraction(1, 3), 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    )
    scaled_box = BRepModel(
        geometry=BRepGeometry(
            vertex_points=src_b.vertex_points,
            vertex_exact_points=src_b.vertex_exact_points,
            vertex_roots=src_b.vertex_roots,
            edge_endpoint_roots=src_b.edge_endpoint_roots,
            coedge_endpoint_roots=src_b.coedge_endpoint_roots,
            edge_vertex_gap_bounds=src_b.edge_vertex_gap_bounds,
            edge_face_gap_bounds=src_b.edge_face_gap_bounds,
            curves=src_b.curves,
            edge_curves=src_b.edge_curves,
            edge_ranges=src_b.edge_ranges,
            edge_vertices=src_b.edge_vertices,
            pcurves=src_b.pcurves,
            coedge_edges=src_b.coedge_edges,
            coedge_senses=src_b.coedge_senses,
            face_loops=src_b.face_loops,
            shell_faces=src_b.shell_faces,
            shell_orientations=src_b.shell_orientations,
            solid_shells=src_b.solid_shells,
            assembly_graph=BRepAssemblyGraph(
                roots=(BRepAssemblyUse("third", placement=scale_third, solid_index=0),),
                definitions=(),
                solid_count=1,
            ),
        ),
        patches=box.patches,
        parameter_bounds=box.parameter_bounds,
        orientation=box.orientation,
        physical_tags=box.physical_tags,
        coordinate_contract=box.coordinate_contract,
        report=box.report,
        trim_domains=box.trim_domains,
    )
    mp_tight = brep_mass_properties(scaled_box, relative_tolerance=1.0e-20)
    assert mp_tight.status == ("unresolved",)
    mp_ok = brep_mass_properties(scaled_box, relative_tolerance=1.0e-12)
    assert mp_ok.status == ("certified",)
    assert mp_ok.exact == (True,)


# ---------------------------------------------------------------------------
# 9. _root_bindings.py, _conic_gaps.py, design/_sketch.py
# ---------------------------------------------------------------------------


def test_root_bindings_rejects_reversed_v_boxes() -> None:
    cyl = CylinderPatch(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        float(Fraction(1, 3)),
        radius_exact=Fraction(1, 3),
    )
    rev = RevolutionSurface(
        LineCurve(
            (float(Fraction(1, 3)), 0.0, 0.0),
            (0.0, 0.0, 1.0),
            origin_exact=(Fraction(1, 3), Fraction(0), Fraction(0)),
        ),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    lo = np.asarray((0.0, 1.0), dtype=np.float64)
    hi = np.asarray((1.0, 0.0), dtype=np.float64)
    with pytest.raises(ValueError, match="ordered"):
        _patch_box(cyl, lo, hi)
    with pytest.raises(ValueError, match="ordered"):
        _exact_cylinder_patch_box(cyl, lo, hi)
    with pytest.raises(ValueError, match="ordered"):
        _exact_line_revolution_box(rev, lo, hi)
    with pytest.raises(ValueError, match="ordered"):
        _patch_box(rev, lo, hi)


def test_conic_gaps_checks_domain_and_region_bounds() -> None:
    plane = PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    unit_region = SurfaceRegion(
        plane, np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
    )
    # Affine line outside region UV [0, 1]^2
    line_3d = LineCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    line_2d = LineCurve((0.0, 0.0), (1.0, 0.0))
    assert native_face_gap_squared(line_3d, line_2d, unit_region, 0.0, 1.0) == Fraction(0)
    assert native_face_gap_squared(line_3d, line_2d, unit_region, 0.0, 2.0) is None

    # BSplineCurve outside parameter_domain or region box
    knots = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    weights = np.ones((2,), dtype=np.float64)
    bsp_3d = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)), dtype=np.float64),
        weights,
        knots,
        1,
    )
    bsp_2d = BSplineCurve(
        np.asarray(((0.0, 0.0), (2.0, 0.0)), dtype=np.float64),
        weights,
        knots,
        1,
    )
    assert native_face_gap_squared(bsp_3d, bsp_2d, unit_region, 0.0, 0.5) == Fraction(0)
    assert native_face_gap_squared(bsp_3d, bsp_2d, unit_region, 0.0, 1.0) is None
    assert native_face_gap_squared(bsp_3d, bsp_2d, unit_region, 0.0, 1.5) is None

    # CircleCurve outside region box
    circ_3d = CircleCurve((0.5, 0.5, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.25)
    circ_2d = CircleCurve((0.5, 0.5), (1.0, 0.0), (0.0, 1.0), 0.25)
    assert native_face_gap_squared(
        circ_3d, circ_2d, unit_region, 0.0, math.pi
    ) == Fraction(0)
    big_3d = CircleCurve((0.5, 0.5, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2.0)
    big_2d = CircleCurve((0.5, 0.5), (1.0, 0.0), (0.0, 1.0), 2.0)
    assert native_face_gap_squared(big_3d, big_2d, unit_region, 0.0, math.pi) is None


def test_sketch_parallel_and_perpendicular_scale_invariant_and_collapsed_undefined() -> (
    None
):
    scale = 2.0**-50
    pts_perp = jnp.asarray(
        ((0.0, 0.0), (scale, 0.0), (0.0, 0.0), (0.0, scale)), dtype=jnp.float64
    )
    lines = jnp.asarray(((0, 1), (2, 3)), dtype=jnp.int32)
    empty_c = jnp.zeros((0, 2), dtype=jnp.float64)
    empty_r = jnp.zeros((0,), dtype=jnp.float64)

    par = Parallel(0, 1)
    perp = Perpendicular(0, 1)
    np.testing.assert_allclose(
        par.residual(pts_perp, lines, empty_c, empty_r), [1.0], rtol=0.0, atol=1.0e-15
    )
    np.testing.assert_allclose(
        perp.residual(pts_perp, lines, empty_c, empty_r), [0.0], rtol=0.0, atol=1.0e-15
    )

    pts_par = jnp.asarray(
        ((0.0, 0.0), (scale, 0.0), (0.0, 0.0), (scale, 0.0)), dtype=jnp.float64
    )
    np.testing.assert_allclose(
        par.residual(pts_par, lines, empty_c, empty_r), [0.0], rtol=0.0, atol=1.0e-15
    )
    np.testing.assert_allclose(
        perp.residual(pts_par, lines, empty_c, empty_r), [1.0], rtol=0.0, atol=1.0e-15
    )

    # Collapsed direction must produce NaN (undefined), not 0.0
    pts_collapsed = jnp.asarray(
        ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)), dtype=jnp.float64
    )
    assert np.isnan(float(par.residual(pts_collapsed, lines, empty_c, empty_r)[0]))
    assert np.isnan(float(perp.residual(pts_collapsed, lines, empty_c, empty_r)[0]))

    # Gradients on nonzero lines must be finite and exact
    grad_par = jax.grad(lambda p: par.residual(p, lines, empty_c, empty_r)[0])(pts_perp)
    assert np.all(np.isfinite(np.asarray(grad_par)))
