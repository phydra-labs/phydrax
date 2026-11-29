#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Contract tests for B-Rep loft, sweep, shell, and thicken invariants."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization._exact_algebraic_geometry import RadicalElement
from phydrax.geometry._cad_revision import (
    AssociationStatus,
    CADRevision,
    CADSelectionSet,
    CADSelector,
)
from phydrax.geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from phydrax.geometry.brep._certified_approximation import (
    CertifiedApproximationContinuity,
    CertifiedApproximationPolicy,
)
from phydrax.geometry.brep._constructors import (
    _Builder,
    assemble_brep_model,
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_extrusion,
    brep_planar_face,
    brep_sphere,
    brep_torus,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._intersection import (
    ConicParameterRoot,
    NativePeriodEndpoint,
    RootEndpoint,
)
from phydrax.geometry.brep._loft_sweep import (
    brep_loft,
    brep_sweep,
    BRepLoftSpec,
    BRepSweepSpec,
)
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import (
    _brep_model_source_revision,
    BRepEntityId,
    BRepGeometry,
    BRepImportReport,
    BRepModel,
    BRepSourceBindingProof,
)
from phydrax.geometry.brep._partition import _entity_text
from phydrax.geometry.brep._patches import (
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    ConicRootLinePCurve,
    CylinderPatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    SurfaceIsoparametricCurve,
    TorusPatch,
)
from phydrax.geometry.brep._shell_thicken import (
    _attach_assembly_graph,
    brep_shell,
    brep_thicken,
    ShellCornerMode,
    ShellDirection,
)
from phydrax.interchange._cad import certify_brep_coedge_face_gap_bounds


def _si() -> SpatialCoordinateContract:
    return SpatialCoordinateContract.si()


def _policy(
    *,
    position_tolerance: float = 1.0e-3,
    angular_tolerance: float = 2.0e-2,
    curvature_tolerance: float | None = None,
    required_continuity: CertifiedApproximationContinuity = "G1",
    max_spans: int = 64,
    max_degree: int = 5,
    require_regularity_proof: bool = True,
) -> CertifiedApproximationPolicy:
    return CertifiedApproximationPolicy(
        mode="certified_bounded",
        position_tolerance=position_tolerance,
        angular_tolerance=angular_tolerance,
        curvature_tolerance=curvature_tolerance,
        required_continuity=required_continuity,
        max_degree=max_degree,
        max_spans=max_spans,
        require_regularity_proof=require_regularity_proof,
    )


def _square_loop(
    half_width: float,
    *,
    reverse: bool = False,
    shift: int = 0,
) -> ProfileLoop:
    verts = [
        (-half_width, -half_width),
        (half_width, -half_width),
        (half_width, half_width),
        (-half_width, half_width),
    ]
    if reverse:
        verts = list(reversed(verts))
    if shift:
        s = shift % len(verts)
        verts = verts[s:] + verts[:s]
    return ProfileLoop.polygon(np.asarray(verts, dtype=np.float64))


def _square_profile(
    half_width: float,
    z: float = 0.0,
    *,
    reverse: bool = False,
    shift: int = 0,
) -> PlanarProfile:
    return PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, z)),
        _square_loop(half_width, reverse=reverse, shift=shift),
    )


def _box_face_by_normal(
    model: BRepModel, target_normal: tuple[float, float, float]
) -> BRepEntityId:
    target = np.asarray(target_normal, dtype=np.float64)
    orientations = np.asarray(model.orientation, dtype=np.float64)
    for idx, patch in enumerate(model.patches):
        if not isinstance(patch, PlanePatch):
            continue
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        normal = orientations[idx] * np.cross(e1, e2)
        normal = normal / float(np.linalg.norm(normal))
        if float(np.dot(normal, target)) > 1.0 - 1.0e-9:
            return model.face_ids[idx]
    raise AssertionError(f"Face with normal {target_normal} not found.")


def _axisymmetric_caps(model: BRepModel) -> list[tuple[float, BRepEntityId]]:
    caps: list[tuple[float, BRepEntityId]] = []
    for idx, patch in enumerate(model.patches):
        if not isinstance(patch, RevolutionSurface):
            continue
        b = np.asarray(model.parameter_bounds[idx], dtype=np.float64)
        witness = patch.exact_quadric_witness((float(b[0, 1]), float(b[1, 1])))
        if (
            witness is not None
            and witness.family == "plane"
            and witness.axial_origin_exact is not None
        ):
            caps.append((float(witness.axial_origin_exact), model.face_ids[idx]))
    caps.sort(key=lambda item: item[0])
    return caps


def _bspline_basis_exact(
    knots: tuple[Fraction, ...], degree: int, param: Fraction
) -> list[Fraction]:
    n_ctrl = len(knots) - degree - 1
    if param == knots[-1]:
        out = [Fraction(0)] * n_ctrl
        out[-1] = Fraction(1)
        return out
    vals = [
        Fraction(1) if knots[i] <= param < knots[i + 1] else Fraction(0)
        for i in range(len(knots) - 1)
    ]
    for p in range(1, degree + 1):
        nxt: list[Fraction] = []
        for i in range(len(knots) - 1 - p):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            t1 = Fraction(0) if d1 == 0 else ((param - knots[i]) / d1) * vals[i]
            t2 = (
                Fraction(0)
                if d2 == 0
                else ((knots[i + p + 1] - param) / d2) * vals[i + 1]
            )
            nxt.append(t1 + t2)
        vals = nxt
    return vals


def _eval_bspline_surface_exact(
    patch: BSplineSurfacePatch, u_val: Fraction, v_val: Fraction
) -> tuple[Fraction, Fraction, Fraction]:
    u_knots = tuple(Fraction(float(k)) for k in np.asarray(patch.u_knots).tolist())
    v_knots = tuple(Fraction(float(k)) for k in np.asarray(patch.v_knots).tolist())
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    wts = np.asarray(patch.weights, dtype=np.float64)
    bu = _bspline_basis_exact(u_knots, patch.u_degree, u_val)
    bv = _bspline_basis_exact(v_knots, patch.v_degree, v_val)
    num = [Fraction(0), Fraction(0), Fraction(0)]
    den = Fraction(0)
    for i, bi in enumerate(bu):
        if bi == 0:
            continue
        for j, bj in enumerate(bv):
            if bj == 0:
                continue
            w = bi * bj * Fraction(float(wts[i, j]))
            den += w
            for c in range(3):
                num[c] += w * Fraction(float(ctrl[i, j, c]))
    return (num[0] / den, num[1] / den, num[2] / den)


def _find_selector(
    model: BRepModel,
    revision: CADRevision,
    *,
    kind: str,
    entity_id: BRepEntityId,
) -> CADSelector:
    qualified_texts = {
        _entity_text(rec.member)
        for rec in model.geometry.qualified_entity_incidence(
            model.source_id, model.source_revision
        )
        if rec.member.kind == kind and rec.member.index == entity_id.index
    }
    matches = [
        revision.select(occ.occurrence_id)
        for occ in revision.occurrences
        if occ.kind == kind and occ.entity_id in qualified_texts
    ]
    assert len(matches) == 1, f"Expected 1 selector for {kind}/{entity_id}, got {matches}"
    return matches[0]


def _all_selectors(revision: CADRevision, *, kind: str) -> list[CADSelector]:
    return [
        revision.select(occ.occurrence_id)
        for occ in revision.occurrences
        if occ.kind == kind
    ]


def _extract_single_face_sheet(
    model: BRepModel, face_idx: int, *, flip_orientation: bool = False
) -> BRepModel:
    """Extract one face from a certified BRepModel as a standalone open sheet."""
    g = model.geometry
    face_loops_src = g.face_loops[face_idx]
    used_coedges: list[int] = [ce for lp in face_loops_src for ce in lp]
    ce_map: dict[int, int] = {ce: idx for idx, ce in enumerate(used_coedges)}
    used_edges: list[int] = []
    e_map: dict[int, int] = {}
    for ce in used_coedges:
        e = g.coedge_edges[ce]
        if e not in e_map:
            e_map[e] = len(used_edges)
            used_edges.append(e)
    used_verts: list[int] = []
    v_map: dict[int, int] = {}
    for e in used_edges:
        for v in g.edge_vertices[e]:
            if v not in v_map:
                v_map[v] = len(used_verts)
                used_verts.append(v)
    used_curves: list[int] = []
    c_map: dict[int, int] = {}
    for e in used_edges:
        c = g.edge_curves[e]
        if c not in c_map:
            c_map[c] = len(used_curves)
            used_curves.append(c)

    target_patch: AbstractSurfacePatch = model.patches[face_idx]

    def _rebind_pair(
        pair: tuple[RootEndpoint | None, RootEndpoint | None],
    ) -> tuple[RootEndpoint | None, RootEndpoint | None]:
        out: list[RootEndpoint | None] = []
        for root in pair:
            if isinstance(root, NativePeriodEndpoint) and root.patch is not None:
                out.append(
                    NativePeriodEndpoint(
                        root.curve,
                        target_patch,
                        root.axis,
                        rational=root.rational,
                        turns=root.turns,
                    )
                )
            else:
                out.append(root)
        return (out[0], out[1])

    new_geom = BRepGeometry(
        vertex_points=np.asarray(g.vertex_points, dtype=np.float64)[used_verts],
        vertex_roots=tuple(g.vertex_roots[v] for v in used_verts),
        vertex_exact_points=(
            None
            if g.vertex_exact_points is None
            else tuple(g.vertex_exact_points[v] for v in used_verts)
        ),
        curves=tuple(g.curves[c] for c in used_curves),
        edge_curves=tuple(c_map[g.edge_curves[e]] for e in used_edges),
        edge_ranges=np.asarray(g.edge_ranges, dtype=np.float64)[used_edges],
        edge_vertices=tuple(
            (v_map[g.edge_vertices[e][0]], v_map[g.edge_vertices[e][1]])
            for e in used_edges
        ),
        edge_endpoint_roots=tuple(
            _rebind_pair(g.edge_endpoint_roots[e]) for e in used_edges
        ),
        coedge_edges=tuple(e_map[g.coedge_edges[ce]] for ce in used_coedges),
        coedge_senses=tuple(g.coedge_senses[ce] for ce in used_coedges),
        pcurves=tuple(g.pcurves[ce] for ce in used_coedges),
        coedge_endpoint_roots=tuple(
            _rebind_pair(g.coedge_endpoint_roots[ce]) for ce in used_coedges
        ),
        face_loops=(tuple(tuple(ce_map[ce] for ce in lp) for lp in face_loops_src),),
        shell_faces=((0,),),
        shell_orientations=((1,),),
        solid_shells=(),
    )
    orient_val = int(np.asarray(model.orientation)[face_idx]) * (
        -1 if flip_orientation else 1
    )
    return assemble_brep_model(
        new_geom,
        (model.patches[face_idx],),
        np.asarray(model.parameter_bounds[face_idx : face_idx + 1], dtype=np.float64),
        np.asarray((orient_val,), dtype=np.int32),
        (model.physical_tags[face_idx],),
        coordinate_contract=model.coordinate_contract,
        source_id=f"{model.source_id}-face-{face_idx}",
        trim_domains=(model.trim_domains[face_idx],),
    )


def _make_bspline_sheet(
    patch: BSplineSurfacePatch,
    *,
    with_hole: bool = False,
    periodic_u: bool = False,
    source_id: str = "test-bspline-sheet",
) -> BRepModel:
    u0 = float(np.asarray(patch.u_knots)[patch.u_degree])
    u1 = float(np.asarray(patch.u_knots)[-patch.u_degree - 1])
    v0 = float(np.asarray(patch.v_knots)[patch.v_degree])
    v1 = float(np.asarray(patch.v_knots)[-patch.v_degree - 1])
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    wts = np.asarray(patch.weights, dtype=np.float64)
    u_k = np.asarray(patch.u_knots, dtype=np.float64)
    v_k = np.asarray(patch.v_knots, dtype=np.float64)

    builder = _Builder()
    v00 = builder.vertex(ctrl[0, 0])
    v10 = v00 if periodic_u else builder.vertex(ctrl[-1, 0])
    v01 = builder.vertex(ctrl[0, -1])
    v11 = v01 if periodic_u else builder.vertex(ctrl[-1, -1])
    e_s = builder.edge(
        BSplineCurve(ctrl[:, 0, :], wts[:, 0], u_k, patch.u_degree),
        u0,
        u1,
        v00,
        v10,
    )
    e_n = builder.edge(
        BSplineCurve(ctrl[:, -1, :], wts[:, -1], u_k, patch.u_degree),
        u0,
        u1,
        v01,
        v11,
    )
    e_w = builder.edge(
        BSplineCurve(ctrl[0, :, :], wts[0, :], v_k, patch.v_degree),
        v0,
        v1,
        v00,
        v01,
    )
    e_e = (
        e_w
        if periodic_u
        else builder.edge(
            BSplineCurve(ctrl[-1, :, :], wts[-1, :], v_k, patch.v_degree),
            v0,
            v1,
            v10,
            v11,
        )
    )
    loops = [
        [
            builder.coedge(e_s, 1, LineCurve((0.0, v0), (1.0, 0.0))),
            builder.coedge(e_e, 1, LineCurve((u1, 0.0), (0.0, 1.0))),
            builder.coedge(e_n, -1, LineCurve((0.0, v1), (1.0, 0.0))),
            builder.coedge(e_w, -1, LineCurve((u0, 0.0), (0.0, 1.0))),
        ]
    ]
    if with_hole:
        ha = (0.25, 0.25)
        hb = (0.25, 0.75)
        hc = (0.75, 0.75)
        hd = (0.75, 0.25)
        pts3 = np.asarray(
            patch.evaluate(jnp.asarray((ha, hb, hc, hd), dtype=np.float64)),
            dtype=np.float64,
        )
        vh = [builder.vertex(pts3[k]) for k in range(4)]
        uv_pts = (ha, hb, hc, hd)
        hole_loop: list[int] = []
        for k in range(4):
            p_a = uv_pts[k]
            p_b = uv_pts[(k + 1) % 4]
            e_h = builder.edge(
                LineCurve(
                    tuple(float(c) for c in pts3[k]),
                    tuple(float(pts3[(k + 1) % 4, c] - pts3[k, c]) for c in range(3)),
                ),
                0.0,
                1.0,
                vh[k],
                vh[(k + 1) % 4],
            )
            hole_loop.append(
                builder.coedge(
                    e_h,
                    1,
                    LineCurve(p_a, (p_b[0] - p_a[0], p_b[1] - p_a[1])),
                )
            )
        loops.append(hole_loop)
    builder.face(
        patch,
        np.asarray(((u0, v0), (u1, v1)), dtype=np.float64),
        1,
        "bspline_sheet",
        loops,
    )
    geom, patches, bounds, orients, tags, trims = builder.geometry(solid=False)
    return assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=_si(),
        source_id=source_id,
        trim_domains=trims,
    )


def _axisymmetric_circle_radii(model: BRepModel) -> list[float]:
    radii: list[float] = []
    for patch in model.patches:
        if isinstance(patch, SpherePatch):
            radii.append(float(patch.radius))
        elif isinstance(patch, TorusPatch):
            radii.append(float(patch.minor_radius))
        elif isinstance(patch, RevolutionSurface) and isinstance(
            patch.curve, CircleCurve
        ):
            radii.append(float(patch.curve.radius))
    return sorted(radii)


def _with_assembly(model: BRepModel, assembly: BRepAssemblyGraph) -> BRepModel:
    attached = _attach_assembly_graph(
        model, assembly, source_id=f"{model.source_id}-assembled", tessellation=None
    )
    assert attached is not None
    return attached


# ---------------------------------------------------------------------------
# Loft & Sweep contracts
# ---------------------------------------------------------------------------


def test_loft_bowtie_global_self_intersection_not_certified() -> None:
    """Open bow-tie polyline loft has nonzero local Jacobian but global crossing."""
    knots = np.asarray((0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0), dtype=np.float64)
    wts = np.ones((4,), dtype=np.float64)
    pts_bot = np.asarray(
        ((0.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0), (2.0, 0.0, 0.0)),
        dtype=np.float64,
    )
    pts_top = pts_bot + np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    sec0 = BSplineCurve(pts_bot, wts, knots, 1)
    sec1 = BSplineCurve(pts_top, wts, knots, 1)

    res = brep_loft(
        (sec0, sec1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=True),
    )
    assert res.status != "certified", res.reason
    assert res.model is None
    assert res.evidence is not None
    assert not res.evidence.non_self_intersection_certified


def test_loft_singular_refused_even_when_require_regularity_proof_false() -> None:
    """Degenerate 180-deg twisted ruled loft cannot certify even if flag is False."""
    sec0 = LineCurve((-1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    sec1 = LineCurve((1.0, 0.0, 1.0), (-2.0, 0.0, 0.0))
    pol = _policy(require_regularity_proof=False)

    res = brep_loft(
        (sec0, sec1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=True, approximation_policy=pol),
    )
    assert res.status == "unresolved"
    assert res.model is None
    assert res.evidence is not None
    assert not res.evidence.regularity_certified


def test_sweep_multi_turn_twist_and_c0_degree_refused() -> None:
    """Continuous twist bounds catch 16*pi twist at max_spans=4 and C0 degree=1."""
    spine = (LineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), 0.0, 1.0)
    # Off-axis open profile so a half-turn displaces points by 2*radius = 3.0.
    prof = LineCurve((1.0, 0.0, 0.0), (1.0, 0.0, 0.0))

    res_twist = brep_sweep(
        prof,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            twist_radians=16.0 * math.pi,
            capped=False,
            approximation_policy=_policy(position_tolerance=1.0e-2, max_spans=4),
        ),
    )
    assert res_twist.status == "unresolved"
    assert res_twist.model is None

    # max_degree=1 with G1 requested on a twisted sweep has C0 interior knots -> must refuse!
    res_c0 = brep_sweep(
        prof,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            twist_radians=0.5 * math.pi,
            capped=False,
            approximation_policy=_policy(
                position_tolerance=1.0,
                angular_tolerance=1.0,
                required_continuity="G1",
                max_degree=1,
                max_spans=64,
            ),
        ),
    )
    assert res_c0.status == "unresolved"
    assert res_c0.model is None


def test_gordon_loft_enforces_position_tolerance_and_g2_curvature_policy() -> None:
    """Gordon enforces position_tolerance; G2 curvature_tolerance refuses None."""
    sec0 = LineCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    sec1 = LineCurve((0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    # Displace guide normally in +y by 5e-6: passes loose compatibility, exceeds 1e-6 tol.
    guide_gap = LineCurve((0.5, 5.0e-6, 0.0), (0.0, 0.0, 1.0))

    res_gap = brep_loft(
        (sec0, sec1),
        coordinate_contract=_si(),
        guide_rails=(guide_gap,),
        spec=BRepLoftSpec(
            approximation_policy=_policy(
                position_tolerance=1.0e-6, angular_tolerance=1.0e-2
            )
        ),
    )
    assert res_gap.status == "unresolved"
    assert res_gap.model is None

    # G2 with explicit curvature_tolerance refuses when curvature_bound is unproved (None).
    g2_pol = _policy(
        position_tolerance=1.0e-2,
        angular_tolerance=1.0e-1,
        curvature_tolerance=1.0e-3,
        required_continuity="G2",
    )
    arc_spine = (
        CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 3.0),
        0.0,
        0.5 * math.pi,
    )
    res_sweep_g2 = brep_sweep(
        _square_loop(0.25),
        arc_spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(capped=True, approximation_policy=g2_pol),
    )
    assert res_sweep_g2.status == "unresolved"
    assert res_sweep_g2.model is None

    # Same G2 curvature_tolerance enforcement on B-spline sheet thickening.
    u_k = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    ctrl = np.asarray(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.04], [0.0, 1.0, 0.0]],
            [[0.5, 0.0, 0.04], [0.5, 0.5, 0.08], [0.5, 1.0, 0.04]],
            [[1.0, 0.0, 0.0], [1.0, 0.5, 0.04], [1.0, 1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    sheet = _make_bspline_sheet(
        BSplineSurfacePatch(ctrl, np.ones((3, 3), dtype=np.float64), u_k, u_k, 2, 2)
    )
    res_thick_g2 = brep_thicken(
        sheet, 0.1, direction="outward", approximation_policy=g2_pol
    )
    assert res_thick_g2.status == "unresolved"
    assert res_thick_g2.model is None


def test_sweep_nearly_straight_quartic_spine_refused_as_exact() -> None:
    """2**-42 sideways-bent quartic Bézier spine must not enter exact straight path."""
    eps = 2.0**-42
    ctrl = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.25),
            (eps, 0.0, 0.5),
            (0.0, 0.0, 0.75),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    knots = np.asarray(
        (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64
    )
    bent_spine = BSplineCurve(ctrl, np.ones((5,), dtype=np.float64), knots, 4)

    res_none = brep_sweep(
        _square_loop(0.2),
        (bent_spine, 0.0, 1.0),
        coordinate_contract=_si(),
        spec=BRepSweepSpec(capped=True, approximation_policy=None),
    )
    assert res_none.status == "unsupported"
    assert res_none.model is None

    res_exact = brep_sweep(
        _square_loop(0.2),
        (bent_spine, 0.0, 1.0),
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=True,
            approximation_policy=CertifiedApproximationPolicy(mode="exact_only"),
        ),
    )
    assert res_exact.status == "unsupported"
    assert res_exact.model is None

    res_approx = brep_sweep(
        _square_loop(0.2),
        (bent_spine, 0.0, 1.0),
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=True,
            approximation_policy=_policy(
                position_tolerance=1.0e-3, angular_tolerance=1.0e-2
            ),
        ),
    )
    assert res_approx.status == "certified", res_approx.reason
    assert res_approx.model is not None


def test_exact_circle_straight_sweep_exact_and_non_cardinal_conic_bounded() -> None:
    """Cardinal full-circle sweep is algebraically exact; irrational frame carries bound."""
    unit_circle = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0)
    spine = (LineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), 0.0, 1.0)

    res_exact = brep_sweep(
        unit_circle,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=False,
            approximation_policy=CertifiedApproximationPolicy(mode="exact_only"),
        ),
    )
    assert res_exact.status == "certified", res_exact.reason
    assert res_exact.model is not None
    assert res_exact.evidence is not None
    assert res_exact.evidence.position_bound == 0.0

    wall = res_exact.model.patches[0]
    assert isinstance(wall, BSplineSurfacePatch)
    for u_frac in (Fraction(1, 8), Fraction(1, 4), Fraction(3, 8), Fraction(5, 8)):
        px, py, pz = _eval_bspline_surface_exact(wall, u_frac, Fraction(1, 2))
        assert px * px + py * py == Fraction(1)
        assert pz == Fraction(1, 2)

    # Irrational RadicalElement conic radius cannot claim exact zero conversion error.
    irrational_circle = CircleCurve(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        math.sqrt(2.0),
        radius_exact=RadicalElement.sqrt(Fraction(2)),
    )
    res_rot_exact = brep_sweep(
        irrational_circle,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=False,
            approximation_policy=CertifiedApproximationPolicy(mode="exact_only"),
        ),
    )
    assert res_rot_exact.status == "unsupported"
    assert res_rot_exact.model is None

    res_rot_approx = brep_sweep(
        irrational_circle,
        spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=False,
            approximation_policy=_policy(
                position_tolerance=1.0e-3, angular_tolerance=1.0e-2
            ),
        ),
    )
    assert res_rot_approx.status == "certified", res_rot_approx.reason
    assert res_rot_approx.evidence is not None
    assert res_rot_approx.evidence.position_bound > 0.0


def test_closed_spine_sweeps_miter_circular_holonomy_and_refusals() -> None:
    """Closed spines weld periodically with zero internal caps & holonomy fix."""
    # 1. Closed square miter sweep (side 4, symmetric square cross-section 0.4 x 0.4)
    sq_pts = (
        (0.0, 0.0, 0.0),
        (4.0, 0.0, 0.0),
        (4.0, 4.0, 0.0),
        (0.0, 4.0, 0.0),
    )
    sq_segs = tuple(
        (
            LineCurve(
                sq_pts[i],
                (
                    sq_pts[(i + 1) % 4][0] - sq_pts[i][0],
                    sq_pts[(i + 1) % 4][1] - sq_pts[i][1],
                    0.0,
                ),
            ),
            0.0,
            1.0,
        )
        for i in range(4)
    )
    res_sq = brep_sweep(
        _square_loop(0.2),
        sq_segs,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(corner_mode="miter", capped=True),
    )
    assert res_sq.status == "certified", res_sq.reason
    assert res_sq.model is not None
    # 4 wall faces, zero internal caps!
    assert len(res_sq.model.patches) == 4
    mp_sq = brep_mass_properties(res_sq.model, relative_tolerance=1.0e-6)
    assert mp_sq.status == ("certified",)
    np.testing.assert_allclose(float(mp_sq.volume[0]), 16.0 * 0.16, rtol=1.0e-6)

    # 2. Closed circular spine sweep (R=3, square section 0.4x0.4 -> polynomial volume check)
    ring_spine = (
        CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 3.0),
        0.0,
        2.0 * math.pi,
    )
    res_ring = brep_sweep(
        _square_loop(0.2),
        ring_spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=True,
            approximation_policy=_policy(
                position_tolerance=1.0e-3, angular_tolerance=2.0e-2
            ),
        ),
    )
    assert res_ring.status == "certified", res_ring.reason
    assert res_ring.model is not None
    assert len(res_ring.model.patches) == 1
    mp_ring = brep_mass_properties(res_ring.model, relative_tolerance=1.0e-4)
    assert mp_ring.status == ("certified",)
    expected_ring = (2.0 * math.pi * 3.0) * 0.16
    np.testing.assert_allclose(float(mp_ring.volume[0]), expected_ring, rtol=2.0e-3)

    # 3. Non-planar 3D C1-closed 4-segment cubic Bezier loop with nonzero RMF holonomy
    def _loop_pt(theta: float) -> np.ndarray:
        return np.asarray(
            (
                3.0 * math.cos(theta),
                3.0 * math.sin(theta),
                0.7 * math.sin(theta)
                + 0.4 * math.sin(2.0 * theta)
                + 0.25 * math.cos(3.0 * theta),
            ),
            dtype=np.float64,
        )

    def _loop_tan(theta: float) -> np.ndarray:
        return np.asarray(
            (
                -3.0 * math.sin(theta),
                3.0 * math.cos(theta),
                0.7 * math.cos(theta)
                + 0.8 * math.cos(2.0 * theta)
                - 0.75 * math.sin(3.0 * theta),
            ),
            dtype=np.float64,
        )

    cubic_knots = np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    hermite_segs: list[tuple[BSplineCurve, float, float]] = []
    dt = 0.5 * math.pi
    for k in range(4):
        th0 = k * dt
        th1 = (k + 1) * dt
        p0 = _loop_pt(th0)
        p1 = _loop_pt(th1 if k < 3 else 0.0)
        d0 = _loop_tan(th0) * dt
        d1 = _loop_tan(th1 if k < 3 else 0.0) * dt
        ctrl_seg = np.stack((p0, p0 + d0 / 3.0, p1 - d1 / 3.0, p1), axis=0)
        hermite_segs.append(
            (
                BSplineCurve(ctrl_seg, np.ones((4,), dtype=np.float64), cubic_knots, 3),
                0.0,
                1.0,
            )
        )
    res_3d = brep_sweep(
        _square_loop(0.15),
        tuple(hermite_segs),
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            capped=True,
            approximation_policy=_policy(
                position_tolerance=2.0e-3, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert res_3d.status == "certified", res_3d.reason
    assert res_3d.model is not None
    assert len(res_3d.model.patches) == 4
    mp_3d = brep_mass_properties(res_3d.model, relative_tolerance=1.0e-3)
    assert mp_3d.status == ("certified",)
    assert float(mp_3d.volume[0]) > 1.5

    # 4. Closed spine refusals: end_scale != 1.0 and non-2*pi-multiple twist
    res_bad_scale = brep_sweep(
        _square_loop(0.2),
        sq_segs,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(end_scale=1.5, capped=True),
    )
    assert res_bad_scale.status in ("unsupported", "unresolved")
    assert res_bad_scale.model is None

    res_bad_twist = brep_sweep(
        _square_loop(0.2),
        ring_spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(
            twist_radians=0.5 * math.pi,
            capped=True,
            approximation_policy=_policy(),
        ),
    )
    assert res_bad_twist.status in ("unsupported", "unresolved")
    assert res_bad_twist.model is None


def test_loft_reversed_seam_closed_gordon_frenet_antiparallel_and_validation() -> None:
    """Reversed seam sign, closed Gordon seam, Frenet inflection, and validation."""
    # 1. Reversed closed section shifted by 1 corner (90 deg -> best_shift = 0.25)
    s0 = _square_profile(1.0, z=0.0, reverse=False, shift=0)
    s1 = _square_profile(1.0, z=2.0, reverse=True, shift=1)
    res_rev = brep_loft(
        (s0, s1),
        coordinate_contract=_si(),
        spec=BRepLoftSpec(ruled=True, closed=True),
    )
    assert res_rev.status == "certified", res_rev.reason
    assert res_rev.model is not None
    mp_rev = brep_mass_properties(res_rev.model, relative_tolerance=1.0e-6)
    assert mp_rev.status == ("certified",)
    np.testing.assert_allclose(float(mp_rev.volume[0]), 8.0, rtol=1.0e-6)

    # 2. Closed Gordon loft with interior guides at u=0.25 and u=0.75 (none at u=0)
    g_u25 = BSplineCurve(
        np.asarray(
            ((1.0, -1.0, 0.0), (1.15, -1.15, 1.0), (1.0, -1.0, 2.0)), dtype=np.float64
        ),
        np.ones((3,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    g_u75 = BSplineCurve(
        np.asarray(
            ((-1.0, 1.0, 0.0), (-1.15, 1.15, 1.0), (-1.0, 1.0, 2.0)), dtype=np.float64
        ),
        np.ones((3,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    res_gordon = brep_loft(
        (_square_profile(1.0, z=0.0), _square_profile(1.0, z=2.0)),
        coordinate_contract=_si(),
        guide_rails=(g_u25, g_u75),
        spec=BRepLoftSpec(
            closed=True,
            approximation_policy=_policy(
                position_tolerance=1.0e-2, angular_tolerance=5.0e-2
            ),
        ),
    )
    assert res_gordon.status == "certified", res_gordon.reason
    assert res_gordon.model is not None
    gaps = res_gordon.model.geometry.edge_face_gap_bounds
    assert gaps is None or float(np.max(np.asarray(gaps))) < 1.0e-6

    # 3. Frenet interior inflection on planar cubic S-curve -> must refuse cleanly
    s_ctrl = np.asarray(
        ((0.0, 0.0, 0.0), (1.0 / 3.0, 0.6, 0.0), (2.0 / 3.0, -0.6, 0.0), (1.0, 0.0, 0.0)),
        dtype=np.float64,
    )
    s_curve = BSplineCurve(
        s_ctrl,
        np.ones((4,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64),
        3,
    )
    res_frenet = brep_sweep(
        _square_loop(0.1),
        (s_curve, 0.0, 1.0),
        coordinate_contract=_si(),
        spec=BRepSweepSpec(frame="frenet", capped=False, approximation_policy=_policy()),
    )
    assert res_frenet.status == "unresolved"
    assert res_frenet.model is None

    # 4. 180-deg antiparallel corner spine -> fails closed cleanly without NaN
    rev_spine = (
        (LineCurve((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)), 0.0, 1.0),
        (LineCurve((2.0, 0.0, 0.0), (-2.0, 0.0, 0.0)), 0.0, 1.0),
    )
    res_anti = brep_sweep(
        _square_loop(0.2),
        rev_spine,
        coordinate_contract=_si(),
        spec=BRepSweepSpec(corner_mode="miter", capped=True),
    )
    assert res_anti.status == "unresolved"
    assert res_anti.model is None

    # 5. ruled=True with non-C0 continuity or explicit tangents raises ValueError
    with pytest.raises(ValueError, match="ruled"):
        BRepLoftSpec(ruled=True, start_continuity="G1")
    with pytest.raises(ValueError, match="ruled"):
        BRepLoftSpec(
            ruled=True, start_tangent=np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        )

    # 6. Non-planar 3D BSplineCurve sweep profile raises ValueError (no silent projection)
    nonplanar_prof = BSplineCurve(
        np.asarray(
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.5)),
            dtype=np.float64,
        ),
        np.ones((4,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0), dtype=np.float64),
        3,
    )
    with pytest.raises(ValueError, match="planar"):
        brep_sweep(
            nonplanar_prof,
            (LineCurve((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), 0.0, 1.0),
            coordinate_contract=_si(),
            spec=BRepSweepSpec(capped=False),
        )


# ---------------------------------------------------------------------------
# Shell & Thicken contracts
# ---------------------------------------------------------------------------


def test_shell_box_rounded_honors_approximation_policy_and_publishes_sound_bounds() -> (
    None
):
    """Rounded box honors approximation policy and certifies sound Bernstein bounds."""
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))
    t = 0.25

    # 1. exact_only refuses polynomial Bézier rounded corners!
    res_exact = brep_shell(
        box,
        removed_faces=(top,),
        thickness=t,
        corner_mode="round",
        direction="outward",
        approximation_policy=CertifiedApproximationPolicy(mode="exact_only"),
    )
    assert res_exact.status == "unsupported"
    assert res_exact.model is None
    assert res_exact.evidence is not None
    assert res_exact.evidence.status == "refused"

    # 2. Tight tolerance at max_degree=6 refuses (deg-6 error exceeds 1e-9)!
    res_tight = brep_shell(
        box,
        removed_faces=(top,),
        thickness=t,
        corner_mode="round",
        direction="outward",
        approximation_policy=_policy(
            position_tolerance=1.0e-9, angular_tolerance=1.0e-2, max_degree=6
        ),
    )
    assert res_tight.status == "unresolved"
    assert res_tight.model is None
    assert res_tight.evidence is not None
    assert res_tight.evidence.status == "unresolved"

    # 3. Higher max_degree=9 adapts and certifies 1e-7 position tolerance honestly!
    pol_hi = _policy(position_tolerance=1.0e-7, angular_tolerance=1.0e-5, max_degree=9)
    res_hi = brep_shell(
        box,
        removed_faces=(top,),
        thickness=t,
        corner_mode="round",
        direction="outward",
        approximation_policy=pol_hi,
    )
    assert res_hi.status == "certified", res_hi.reason
    assert res_hi.model is not None
    assert res_hi.evidence is not None
    assert res_hi.evidence.position_bound > 0.0
    assert res_hi.evidence.within_policy(pol_hi)
    assert "exact rational" not in res_hi.reason.lower()

    # 4. Default approximation_policy=None still publishes honest sound evidence (never None / exact)!
    res_def = brep_shell(
        box,
        removed_faces=(top,),
        thickness=t,
        corner_mode="round",
        direction="outward",
    )
    assert res_def.status == "certified", res_def.reason
    assert res_def.model is not None
    assert res_def.evidence is not None
    assert res_def.evidence.position_bound > 0.0
    assert "exact rational" not in res_def.reason.lower()
    grid = np.linspace(0.0, 1.0, 9, dtype=np.float64)
    uv = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape((-1, 2))
    uv_j = jnp.asarray(uv, dtype=np.float64)
    corners = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (2.0, 2.0, 0.0),
        ),
        dtype=np.float64,
    )
    octant_count = 0
    for patch in res_def.model.patches:
        if (
            isinstance(patch, BSplineSurfacePatch)
            and patch.u_degree >= 6
            and patch.v_degree >= 6
        ):
            octant_count += 1
            pts = np.asarray(patch.evaluate(uv_j), dtype=np.float64)
            dists = np.linalg.norm(corners - pts.mean(axis=0), axis=1)
            center = corners[int(np.argmin(dists))]
            rad_err = float(np.max(np.abs(np.linalg.norm(pts - center, axis=1) - t)))
            assert rad_err <= res_def.evidence.position_bound
    # 4 rounded corners, each decomposed into 3 equiangular Bezier quads = 12 patches.
    assert octant_count == 12


def test_shell_variable_planar_motion_detects_3d_crossing_and_collinear_overlap() -> None:
    """Variable planar shelling detects s in (0,1) pass-through & det==0 overlap."""
    u_loop = ProfileLoop.polygon(
        np.asarray(
            (
                (0.0, 0.0),
                (4.0, 0.0),
                (4.0, 3.0),
                (3.0, 3.0),
                (3.0, 1.0),
                (1.0, 1.0),
                (1.0, 3.0),
                (0.0, 3.0),
            ),
            dtype=np.float64,
        )
    )
    u_solid = brep_extrusion(
        PlanarProfile(ProfilePlane((0.0, 0.0, 0.0)), u_loop),
        (0.0, 0.0, 2.0),
        coordinate_contract=_si(),
    )
    top = _box_face_by_normal(u_solid, (0.0, 0.0, 1.0))
    inner_left: BRepEntityId | None = None
    inner_right: BRepEntityId | None = None
    orients = np.asarray(u_solid.orientation, dtype=np.float64)
    for idx, patch in enumerate(u_solid.patches):
        if not isinstance(patch, PlanePatch):
            continue
        n = orients[idx] * np.cross(
            np.asarray(patch.first_axis, dtype=np.float64),
            np.asarray(patch.second_axis, dtype=np.float64),
        )
        n = n / float(np.linalg.norm(n))
        orig = np.asarray(patch.origin, dtype=np.float64)
        if abs(float(n[0]) - 1.0) < 1.0e-9 and abs(float(orig[0]) - 1.0) < 1.0e-9:
            inner_left = u_solid.face_ids[idx]
        if abs(float(n[0]) + 1.0) < 1.0e-9 and abs(float(orig[0]) - 3.0) < 1.0e-9:
            inner_right = u_solid.face_ids[idx]
    assert inner_left is not None and inner_right is not None

    # 1. Opposing inner walls pass completely through each other during s in (0, 1).
    res_pass = brep_shell(
        u_solid,
        removed_faces=(top,),
        thickness=0.2,
        per_face_thickness={inner_left: 3.5, inner_right: 0.2},
        direction="outward",
    )
    assert res_pass.status == "unresolved"
    assert res_pass.model is None

    # 2. Exact collinear overlap (det == 0) at s = 1 (both land on x = 2.0).
    res_collinear = brep_shell(
        u_solid,
        removed_faces=(top,),
        thickness=0.2,
        per_face_thickness={inner_left: 1.0, inner_right: 1.0},
        direction="outward",
    )
    assert res_collinear.status == "unresolved"
    assert res_collinear.model is None


def test_shell_planar_disconnected_islands_holed_rim_and_vertex_only_contact() -> None:
    """Disconnected kept islands, holed rim faces, & vertex-only contact."""
    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_si())
    sides = (
        _box_face_by_normal(box, (1.0, 0.0, 0.0)),
        _box_face_by_normal(box, (-1.0, 0.0, 0.0)),
        _box_face_by_normal(box, (0.0, 1.0, 0.0)),
        _box_face_by_normal(box, (0.0, -1.0, 0.0)),
    )
    modes: tuple[tuple[ShellCornerMode, ShellDirection], ...] = (
        ("intersection", "inward"),
        ("round", "outward"),
    )
    for mode, direction in modes:
        res_split = brep_shell(
            box,
            removed_faces=sides,
            thickness=0.25,
            corner_mode=mode,
            direction=direction,
        )
        assert res_split.status == "certified", f"{mode}/{direction}: {res_split.reason}"
        assert res_split.model is not None
        assert len(res_split.model.geometry.solid_shells) == 2
        assert len(res_split.model.geometry.shell_faces) == 2
        assert res_split.model.geometry.solid_shells == ((0,), (1,))
        mp_split = brep_mass_properties(res_split.model, relative_tolerance=1.0e-6)
        assert mp_split.status == ("certified", "certified")
        np.testing.assert_allclose(
            float(np.sum(np.asarray(mp_split.volume))), 3.0, rtol=1.0e-6
        )

    # 2. Holed plate with top face removed -> 2 separate rim faces (no 4-loop invalid face!)
    plate = brep_extrusion(
        PlanarProfile(
            ProfilePlane((0.0, 0.0, 0.0)),
            ProfileLoop.polygon(
                np.asarray(
                    ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)), dtype=np.float64
                )
            ),
            holes=(
                ProfileLoop.polygon(
                    np.asarray(
                        ((1.25, 1.25), (2.75, 1.25), (2.75, 2.75), (1.25, 2.75)),
                        dtype=np.float64,
                    )
                ),
            ),
        ),
        (0.0, 0.0, 2.0),
        coordinate_contract=_si(),
    )
    top_plate = _box_face_by_normal(plate, (0.0, 0.0, 1.0))
    res_holed = brep_shell(plate, removed_faces=(top_plate,), thickness=0.2)
    assert res_holed.status == "certified", res_holed.reason
    assert res_holed.model is not None
    assert max(len(loops) for loops in res_holed.model.geometry.face_loops) <= 2
    mp_holed = brep_mass_properties(res_holed.model, relative_tolerance=1.0e-7)
    assert mp_holed.status == ("certified",)
    expected_holed = (16.0 - 2.25) * 2.0 - (3.6**2 - 1.9**2) * 1.8
    np.testing.assert_allclose(float(mp_holed.volume[0]), expected_holed, rtol=1.0e-7)

    # 3. Vertex-only removed-face contact on regular octahedron -> clean typed refusal, no crash
    oct_pts = (
        (2.0, 0.0, 0.0),
        (-2.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, -2.0, 0.0),
        (0.0, 0.0, 2.0),
        (0.0, 0.0, -2.0),
    )
    oct_tris = (
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    )
    builder = _Builder()
    v_ids = [builder.vertex(p) for p in oct_pts]
    edge_map: dict[tuple[int, int], int] = {}
    for a, b, c in oct_tris:
        pa = np.asarray(oct_pts[a], dtype=np.float64)
        pb = np.asarray(oct_pts[b], dtype=np.float64)
        pc = np.asarray(oct_pts[c], dtype=np.float64)
        # Exact integer orthogonal axes on x/y/z octant faces (|e1|^2=2, |e2|^2=6).
        e1 = 0.5 * (pb - pa)
        n_s = np.sign(np.cross(pb - pa, pc - pa))
        e2 = np.cross(n_s, e1)
        patch = PlanePatch(
            tuple(float(x) for x in pa),
            tuple(float(x) for x in e1),
            tuple(float(x) for x in e2),
        )
        coedges: list[int] = []
        tri_vs = (a, b, c)
        uv_tri: list[tuple[float, float]] = [(0.0, 0.0), (2.0, 0.0), (1.0, 1.0)]
        for idx_k in range(3):
            u_idx = tri_vs[idx_k]
            w_idx = tri_vs[(idx_k + 1) % 3]
            uv_u = uv_tri[idx_k]
            uv_w = uv_tri[(idx_k + 1) % 3]
            key = (u_idx, w_idx) if u_idx < w_idx else (w_idx, u_idx)
            if key not in edge_map:
                p_lo = np.asarray(oct_pts[key[0]], dtype=np.float64)
                p_hi = np.asarray(oct_pts[key[1]], dtype=np.float64)
                edge_map[key] = builder.edge(
                    LineCurve(
                        tuple(float(x) for x in p_lo),
                        tuple(float(x) for x in (p_hi - p_lo)),
                    ),
                    0.0,
                    1.0,
                    v_ids[key[0]],
                    v_ids[key[1]],
                )
            orient = 1 if u_idx < w_idx else -1
            if orient == 1:
                pcurve = LineCurve(uv_u, (uv_w[0] - uv_u[0], uv_w[1] - uv_u[1]))
            else:
                pcurve = LineCurve(uv_w, (uv_u[0] - uv_w[0], uv_u[1] - uv_w[1]))
            coedges.append(builder.coedge(edge_map[key], orient, pcurve))
        us = [pt[0] for pt in uv_tri]
        vs = [pt[1] for pt in uv_tri]
        builder.face(
            patch,
            np.asarray(((min(us), min(vs)), (max(us), max(vs))), dtype=np.float64),
            1,
            f"oct_{a}_{b}_{c}",
            [coedges],
        )
    geom, patches, bounds, orients, tags, trims = builder.geometry(solid=True)
    octa = assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=_si(),
        source_id="test-octahedron",
        trim_domains=trims,
    )
    res_oct = brep_shell(
        octa,
        removed_faces=(octa.face_ids[0], octa.face_ids[2]),
        thickness=0.2,
    )
    assert res_oct.status in ("unresolved", "unsupported")
    assert res_oct.model is None


def test_thicken_revolved_cylinder_preserves_height_frame_and_sense() -> None:
    """RevolutionSurface cylinder thickening preserves z-range, frame, & sense."""
    # 1. Native RevolutionSurface cylinder wall has generator parameter t in [0, 1] for height 4!
    cyl_up = brep_cylinder(2.0, 4.0, coordinate_contract=_si())
    wall_up_idx = next(
        idx
        for idx, p in enumerate(cyl_up.patches)
        if isinstance(p, RevolutionSurface)
        and (
            w := p.exact_quadric_witness(
                (
                    float(cyl_up.parameter_bounds[idx, 0, 1]),
                    float(cyl_up.parameter_bounds[idx, 1, 1]),
                )
            )
        )
        is not None
        and w.family == "cylinder"
    )
    sheet_up = _extract_single_face_sheet(cyl_up, wall_up_idx)
    res_up = brep_thicken(sheet_up, 0.5, direction="outward")
    assert res_up.status == "certified", res_up.reason
    assert res_up.model is not None
    mp_up = brep_mass_properties(res_up.model, relative_tolerance=1.0e-5)
    assert mp_up.status == ("certified",)
    expected_up = math.pi * (2.5**2 - 2.0**2) * 4.0
    np.testing.assert_allclose(float(mp_up.volume[0]), expected_up, rtol=1.0e-5)
    z_up = np.asarray(res_up.model.geometry.vertex_points, dtype=np.float64)[:, 2]
    np.testing.assert_allclose(
        (float(z_up.min()), float(z_up.max())), (0.0, 4.0), atol=1.0e-12
    )

    # 2. Downward-axis shifted cylinder wall (base_center=(0,0,4), axis=(0,0,-1)) + inward normal!
    cyl_down = brep_cylinder(
        2.0,
        4.0,
        base_center=(0.0, 0.0, 4.0),
        axis=(0.0, 0.0, -1.0),
        coordinate_contract=_si(),
    )
    wall_down_idx = next(
        idx
        for idx, p in enumerate(cyl_down.patches)
        if isinstance(p, RevolutionSurface)
        and (
            w := p.exact_quadric_witness(
                (
                    float(cyl_down.parameter_bounds[idx, 0, 1]),
                    float(cyl_down.parameter_bounds[idx, 1, 1]),
                )
            )
        )
        is not None
        and w.family == "cylinder"
    )
    sheet_down = _extract_single_face_sheet(
        cyl_down, wall_down_idx, flip_orientation=True
    )
    res_down = brep_thicken(sheet_down, 0.5, direction="outward")
    assert res_down.status == "certified", res_down.reason
    assert res_down.model is not None
    mp_down = brep_mass_properties(res_down.model, relative_tolerance=1.0e-5)
    assert mp_down.status == ("certified",)
    # Flipped normal points inward -> "outward" moves R from 2.0 down to 1.5 over z in [0, 4]!
    expected_down = math.pi * (2.0**2 - 1.5**2) * 4.0
    np.testing.assert_allclose(float(mp_down.volume[0]), expected_down, rtol=1.0e-5)
    z_down = np.asarray(res_down.model.geometry.vertex_points, dtype=np.float64)[:, 2]
    np.testing.assert_allclose(
        (float(z_down.min()), float(z_down.max())), (0.0, 4.0), atol=1.0e-12
    )


def test_thicken_curved_sheets_holes_neg_cone_periodic_bspline_and_global_collision() -> (
    None
):
    """Holes refused, neg-oriented cone positive, periodic no baffle, global check."""
    # 1. Cylinder sheet with interior hole loop -> MUST refuse (unsupported)
    cyl_patch = CylinderPatch(
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 2.0
    )
    angle = 0.5 * math.pi
    height = 3.0
    corners = np.asarray(
        cyl_patch.evaluate(
            jnp.asarray(
                ((0.0, 0.0), (angle, 0.0), (angle, height), (0.0, height)),
                dtype=np.float64,
            )
        ),
        dtype=np.float64,
    )
    builder = _Builder()
    v00 = builder.vertex(corners[0])
    v10 = builder.vertex(corners[1])
    v11 = builder.vertex(corners[2])
    v01 = builder.vertex(corners[3])
    e0 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 1, 0.0, parameter_range=(0.0, angle)),
        0.0,
        angle,
        v00,
        v10,
    )
    e1 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 0, angle, parameter_range=(0.0, height)),
        0.0,
        height,
        v10,
        v11,
    )
    e2 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 1, height, parameter_range=(0.0, angle)),
        0.0,
        angle,
        v01,
        v11,
    )
    e3 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 0, 0.0, parameter_range=(0.0, height)),
        0.0,
        height,
        v00,
        v01,
    )
    hole_uv = ((0.4, 1.0), (0.4, 2.0), (1.0, 2.0), (1.0, 1.0))
    hole_pts = np.asarray(
        cyl_patch.evaluate(jnp.asarray(hole_uv, dtype=np.float64)), dtype=np.float64
    )
    vh = [builder.vertex(hole_pts[k]) for k in range(4)]
    eh0 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 0, 0.4, parameter_range=(1.0, 2.0)),
        1.0,
        2.0,
        vh[0],
        vh[1],
    )
    eh1 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 1, 2.0, parameter_range=(0.4, 1.0)),
        0.4,
        1.0,
        vh[1],
        vh[2],
    )
    eh2 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 0, 1.0, parameter_range=(1.0, 2.0)),
        1.0,
        2.0,
        vh[3],
        vh[2],
    )
    eh3 = builder.edge(
        SurfaceIsoparametricCurve(cyl_patch, 1, 1.0, parameter_range=(0.4, 1.0)),
        0.4,
        1.0,
        vh[0],
        vh[3],
    )
    hole_ce = [
        builder.coedge(eh0, 1, LineCurve((0.4, 0.0), (0.0, 1.0))),
        builder.coedge(eh1, 1, LineCurve((0.0, 2.0), (1.0, 0.0))),
        builder.coedge(eh2, -1, LineCurve((1.0, 0.0), (0.0, 1.0))),
        builder.coedge(eh3, -1, LineCurve((0.0, 1.0), (1.0, 0.0))),
    ]
    builder.face(
        cyl_patch,
        np.asarray(((0.0, 0.0), (angle, height)), dtype=np.float64),
        1,
        "holed_cyl",
        [
            [
                builder.coedge(e0, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                builder.coedge(e1, 1, LineCurve((angle, 0.0), (0.0, 1.0))),
                builder.coedge(e2, -1, LineCurve((0.0, height), (1.0, 0.0))),
                builder.coedge(e3, -1, LineCurve((0.0, 0.0), (0.0, 1.0))),
            ],
            hole_ce,
        ],
    )
    geom, patches, bounds, orients, tags, trims = builder.geometry(solid=False)
    holed_cyl = assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=_si(),
        source_id="test-holed-cyl",
        trim_domains=trims,
    )
    res_hc = brep_thicken(holed_cyl, 0.2, direction="outward")
    assert res_hc.status == "unsupported"
    assert res_hc.model is None

    # 2. BSplineSurfacePatch sheet with interior hole -> MUST refuse (unsupported)
    u_k = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    ctrl_flat = np.asarray(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]],
            [[0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 1.0, 0.0]],
            [[1.0, 0.0, 0.0], [1.0, 0.5, 0.0], [1.0, 1.0, 0.0]],
        ],
        dtype=np.float64,
    )
    holed_bspline = _make_bspline_sheet(
        BSplineSurfacePatch(ctrl_flat, np.ones((3, 3), dtype=np.float64), u_k, u_k, 2, 2),
        with_hole=True,
    )
    res_hb = brep_thicken(
        holed_bspline, 0.1, direction="outward", approximation_policy=_policy()
    )
    assert res_hb.status == "unsupported"
    assert res_hb.model is None

    # 3. Negatively oriented full-turn ConePatch sheet -> certifies with positive volume!
    semi = math.atan2(-0.5, 2.0)
    cone_patch = ConePatch(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        2.0,
        semi,
    )
    cb = _Builder()
    p_c0 = (Fraction(2), Fraction(0), Fraction(0))
    p_c3 = (Fraction(3, 2), Fraction(0), Fraction(2))
    v_c0 = cb.vertex((2.0, 0.0, 0.0), exact_point=p_c0)
    v_c3 = cb.vertex((1.5, 0.0, 2.0), exact_point=p_c3)
    c_bot_cone = CircleCurve(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        2.0,
        center_exact=(Fraction(0), Fraction(0), Fraction(0)),
        first_axis_exact=(Fraction(1), Fraction(0), Fraction(0)),
        second_axis_exact=(Fraction(0), Fraction(1), Fraction(0)),
        radius_exact=Fraction(2),
    )
    c_top_cone = CircleCurve(
        (0.0, 0.0, 2.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        1.5,
        center_exact=(Fraction(0), Fraction(0), Fraction(2)),
        first_axis_exact=(Fraction(1), Fraction(0), Fraction(0)),
        second_axis_exact=(Fraction(0), Fraction(1), Fraction(0)),
        radius_exact=Fraction(3, 2),
    )
    two_pi = 2.0 * math.pi
    rc0 = ConicParameterRoot(c_bot_cone, Fraction(1), Fraction(0), turns=0)
    rc1 = ConicParameterRoot(c_bot_cone, Fraction(1), Fraction(0), turns=1)
    ce0 = cb.edge(c_bot_cone, 0.0, two_pi, v_c0, v_c0)
    cb.native_curve_phase(ce0)
    ce2 = cb.edge(c_top_cone, 0.0, two_pi, v_c3, v_c3)
    cb.native_curve_phase(ce2)
    ce_seam = cb.edge(ExactLineCurve(p_c0, p_c3), 0.0, 1.0, v_c0, v_c3)
    cb.face(
        cone_patch,
        np.asarray(((0.0, 0.0), (two_pi, 2.0)), dtype=np.float64),
        -1,
        "neg_cone_sheet",
        [
            [
                cb.coedge(ce0, 1, LineCurve((0.0, 0.0), (1.0, 0.0))),
                cb.coedge(
                    ce_seam,
                    1,
                    ConicRootLinePCurve(
                        rc1, Fraction(0), Fraction(2), angle_realization=two_pi
                    ),
                ),
                cb.coedge(ce2, -1, LineCurve((0.0, 2.0), (1.0, 0.0))),
                cb.coedge(
                    ce_seam,
                    -1,
                    ConicRootLinePCurve(
                        rc0, Fraction(0), Fraction(2), angle_realization=0.0
                    ),
                ),
            ]
        ],
    )
    c_geom_raw, c_patches, c_bounds, c_orients, c_tags, c_trims = cb.geometry(solid=False)
    c_gaps = certify_brep_coedge_face_gap_bounds(
        c_geom_raw, c_patches, c_bounds, max_tolerance=1.0e-3
    )
    c_geom = BRepGeometry(
        vertex_points=c_geom_raw.vertex_points,
        vertex_exact_points=c_geom_raw.vertex_exact_points,
        vertex_roots=c_geom_raw.vertex_roots,
        edge_endpoint_roots=c_geom_raw.edge_endpoint_roots,
        coedge_endpoint_roots=c_geom_raw.coedge_endpoint_roots,
        edge_vertex_gap_bounds=c_geom_raw.edge_vertex_gap_bounds,
        edge_face_gap_bounds=c_gaps,
        curves=c_geom_raw.curves,
        edge_curves=c_geom_raw.edge_curves,
        edge_ranges=c_geom_raw.edge_ranges,
        edge_vertices=c_geom_raw.edge_vertices,
        pcurves=c_geom_raw.pcurves,
        coedge_edges=c_geom_raw.coedge_edges,
        coedge_senses=c_geom_raw.coedge_senses,
        face_loops=c_geom_raw.face_loops,
        shell_faces=c_geom_raw.shell_faces,
        shell_orientations=c_geom_raw.shell_orientations,
        solid_shells=c_geom_raw.solid_shells,
    )
    c_report = BRepImportReport(
        source_id="test-neg-cone-sheet",
        source_digest=hashlib.sha256(b"test-neg-cone-sheet").hexdigest(),
        source_format="native",
        coordinate_contract=_si(),
        import_policy_id=hashlib.sha256(b"native-exact").hexdigest(),
        num_solids=c_geom.topology.num_solids,
        num_faces=c_geom.topology.num_faces,
        num_edges=c_geom.topology.num_edges,
        num_vertices=c_geom.topology.num_vertices,
        converted_surface_count=0,
        curve_surface_tolerance=float(max(c_gaps, default=0.0)),
        curve_surface_scale=1.0,
    )
    c_signs = np.asarray(c_orients, dtype=np.float64)
    c_rev = _brep_model_source_revision(
        c_geom, c_patches, c_bounds, c_signs, c_trims, c_tags, _si(), c_report
    )
    neg_cone = BRepModel(
        geometry=c_geom,
        patches=c_patches,
        parameter_bounds=c_bounds,
        orientation=c_signs,
        trim_domains=c_trims,
        physical_tags=c_tags,
        coordinate_contract=_si(),
        report=c_report,
        binding_proof=BRepSourceBindingProof(c_rev),
    )
    res_nc = brep_thicken(neg_cone, 0.3, direction="outward")
    assert res_nc.status == "certified", res_nc.reason
    assert res_nc.model is not None
    mp_nc = brep_mass_properties(res_nc.model, relative_tolerance=1.0e-5)
    assert mp_nc.status == ("certified",)
    assert float(mp_nc.volume[0]) > 0.0

    # 4. Periodic u-closed BSplineSurfacePatch tube -> 4 faces (ZERO internal baffles!)
    r_tube = 2.0
    n_seg = 12
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float64)
    k_bez = (4.0 / 3.0) * math.tan(math.pi / (2.0 * n_seg))
    tube_xy: list[tuple[float, float]] = []
    for i in range(n_seg):
        a0 = float(angles[i])
        a1 = float(angles[i + 1])
        p0 = (r_tube * math.cos(a0), r_tube * math.sin(a0))
        t0 = (-r_tube * math.sin(a0), r_tube * math.cos(a0))
        p1 = (r_tube * math.cos(a1), r_tube * math.sin(a1))
        t1 = (-r_tube * math.sin(a1), r_tube * math.cos(a1))
        if i == 0:
            tube_xy.append(p0)
        tube_xy.append((p0[0] + k_bez * t0[0], p0[1] + k_bez * t0[1]))
        tube_xy.append((p1[0] - k_bez * t1[0], p1[1] - k_bez * t1[1]))
        tube_xy.append(p1)
    tube_xy[-1] = tube_xy[0]
    n_u = len(tube_xy)
    tube_uk_list = [0.0] * 4
    for i in range(1, n_seg):
        val = i / n_seg
        tube_uk_list.extend([val, val, val])
    tube_uk_list.extend([1.0] * 4)
    tube_uk = np.asarray(tube_uk_list, dtype=np.float64)
    tube_vk = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    tube_ctrl = np.zeros((n_u, 2, 3), dtype=np.float64)
    for i, (x, y) in enumerate(tube_xy):
        tube_ctrl[i, 0, :] = (x, y, 0.0)
        tube_ctrl[i, 1, :] = (x, y, 2.0)
    periodic_sheet = _make_bspline_sheet(
        BSplineSurfacePatch(
            tube_ctrl,
            np.ones((n_u, 2), dtype=np.float64),
            tube_uk,
            tube_vk,
            3,
            1,
        ),
        periodic_u=True,
        source_id="test-periodic-tube",
    )
    res_per = brep_thicken(
        periodic_sheet,
        0.2,
        direction="outward",
        approximation_policy=_policy(position_tolerance=1.0e-2, angular_tolerance=5.0e-2),
    )
    assert res_per.status == "certified", res_per.reason
    assert res_per.model is not None
    assert len(res_per.model.patches) == 4
    mp_per = brep_mass_properties(res_per.model, relative_tolerance=1.0e-3)
    assert mp_per.status == ("certified",)
    expected_tube = math.pi * (2.2**2 - 2.0**2) * 2.0
    np.testing.assert_allclose(float(mp_per.volume[0]), expected_tube, rtol=1.0e-2)

    # 5. Deep omega/keyhole BSplineSurfacePatch with small local curvature but global arm clash
    omega_xy = np.asarray(
        (
            (-0.25, 2.5),
            (-1.2, 2.5),
            (-2.6, 1.0),
            (-2.0, -1.6),
            (0.0, -2.6),
            (2.0, -1.6),
            (2.6, 1.0),
            (1.2, 2.5),
            (0.25, 2.5),
        ),
        dtype=np.float64,
    )
    n_om = omega_xy.shape[0]
    om_uk = np.asarray(
        (0.0, 0.0, 0.0, 1 / 7, 2 / 7, 3 / 7, 4 / 7, 5 / 7, 6 / 7, 1.0, 1.0, 1.0),
        dtype=np.float64,
    )
    om_vk = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    om_ctrl = np.zeros((n_om, 2, 3), dtype=np.float64)
    for i in range(n_om):
        om_ctrl[i, 0, :] = (omega_xy[i, 0], omega_xy[i, 1], 0.0)
        om_ctrl[i, 1, :] = (omega_xy[i, 0], omega_xy[i, 1], 1.0)
    omega_sheet = _make_bspline_sheet(
        BSplineSurfacePatch(
            om_ctrl, np.ones((n_om, 2), dtype=np.float64), om_uk, om_vk, 2, 1
        ),
        source_id="test-omega-collision",
    )
    res_om_in = brep_thicken(
        omega_sheet,
        0.6,
        direction="inward",
        approximation_policy=_policy(position_tolerance=1.0e-2, angular_tolerance=5.0e-2),
    )
    res_om_out = brep_thicken(
        omega_sheet,
        0.6,
        direction="outward",
        approximation_policy=_policy(position_tolerance=1.0e-2, angular_tolerance=5.0e-2),
    )
    collided = res_om_in if res_om_in.status != "certified" else res_om_out
    assert collided.status == "unresolved"
    assert collided.model is None
    assert collided.evidence is not None
    assert not collided.evidence.non_self_intersection_certified


def test_shell_preserves_assembly_placement_multiplicity_and_refuses_invalid() -> None:
    """Assembly translation & multiplicity preserved; non-isometric/hollow refused."""
    sphere = brep_sphere(2.0, coordinate_contract=_si())

    # 1. Translated single sphere occurrence at (10, 0, 0)
    t_place = BRepAffinePlacement.from_matrix(
        (
            (1, 0, 0, 10),
            (0, 1, 0, 0),
            (0, 0, 1, 0),
            (0, 0, 0, 1),
        )
    )
    translated_sphere = _with_assembly(
        sphere,
        BRepAssemblyGraph(
            roots=(BRepAssemblyUse("shifted-sphere", placement=t_place, solid_index=0),),
            definitions=(),
            solid_count=1,
        ),
    )
    res_trans = brep_shell(translated_sphere, removed_faces=(), thickness=0.5)
    assert res_trans.status == "certified", res_trans.reason
    assert res_trans.model is not None
    assert res_trans.model.geometry.assembly_graph is not None
    assert len(res_trans.model.geometry.shell_faces) == 2
    assert res_trans.model.geometry.assembly_graph.roots[0].placement == t_place
    trans_occs = tuple(res_trans.model.geometry.iter_occurrences())
    assert len(trans_occs) == 1
    assert trans_occs[0].path == ("shifted-sphere",)
    assert trans_occs[0].placement == t_place
    trans_radii = _axisymmetric_circle_radii(res_trans.model)
    np.testing.assert_allclose(trans_radii, (1.5, 2.0), rtol=0.0, atol=1.0e-12)

    # 2. Multi-occurrence assembly (2 sphere instances -> both occurrences & placements preserved!)
    two_spheres = _with_assembly(
        sphere,
        BRepAssemblyGraph(
            roots=(
                BRepAssemblyUse(
                    "sphere-a", placement=BRepAffinePlacement.identity(), solid_index=0
                ),
                BRepAssemblyUse("sphere-b", placement=t_place, solid_index=0),
            ),
            definitions=(),
            solid_count=1,
        ),
    )
    res_two = brep_shell(two_spheres, removed_faces=(), thickness=0.5)
    assert res_two.status == "certified", res_two.reason
    assert res_two.model is not None
    two_occs = tuple(res_two.model.geometry.iter_occurrences())
    assert len(two_occs) == 2
    assert tuple(o.path for o in two_occs) == (("sphere-a",), ("sphere-b",))
    assert two_occs[0].placement == BRepAffinePlacement.identity()
    assert two_occs[1].placement == t_place
    assert len(res_two.model.geometry.shell_faces) == 2

    # 3. Non-isometric scaled sphere -> refused (unsupported)
    scale_place = BRepAffinePlacement.from_matrix(
        (
            (2, 0, 0, 0),
            (0, 1, 0, 0),
            (0, 0, 1, 0),
            (0, 0, 0, 1),
        )
    )
    scaled_sphere = _with_assembly(
        sphere,
        BRepAssemblyGraph(
            roots=(BRepAssemblyUse("stretched", placement=scale_place, solid_index=0),),
            definitions=(),
            solid_count=1,
        ),
    )
    res_scaled = brep_shell(scaled_sphere, removed_faces=(), thickness=0.5)
    assert res_scaled.status == "unsupported"
    assert res_scaled.model is None

    # 4. Already-hollow 2-shell solid -> refused (unsupported)
    box = brep_box((0.0, 0.0, 0.0), (4.0, 4.0, 4.0), coordinate_contract=_si())
    hollow_box = brep_shell(box, removed_faces=(), thickness=0.5)
    assert hollow_box.status == "certified" and hollow_box.model is not None
    res_reshell = brep_shell(hollow_box.model, removed_faces=(), thickness=0.2)
    assert res_reshell.status == "unsupported"
    assert res_reshell.model is None


def test_shell_and_thicken_association_graph_resolves_qualified_occurrences() -> None:
    """AssociationGraph resolves qualified occurrences & truthful coverage."""
    # 1. Open-top box shell
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_si())
    top = _box_face_by_normal(box, (0.0, 0.0, 1.0))
    bottom = _box_face_by_normal(box, (0.0, 0.0, -1.0))
    res_box = brep_shell(box, removed_faces=(top,), thickness=0.25)
    assert res_box.status == "certified"
    assert res_box.association_graph is not None
    graph = res_box.association_graph
    assert graph.transaction.coverage.source_exhaustive
    assert graph.transaction.coverage.target_exhaustive

    src_bottom = _find_selector(box, graph.source_revision, kind="face", entity_id=bottom)
    res_bot = graph.resolve_target(src_bottom)
    assert res_bot.status is AssociationStatus.MULTIPLE
    assert len(res_bot.candidate_selectors) == 2

    src_top = _find_selector(box, graph.source_revision, kind="face", entity_id=top)
    res_top = graph.resolve_target(src_top)
    assert res_top.status is AssociationStatus.NO_PREIMAGE
    assert res_top.relation == "deleted"

    transported = graph.resolve_target_selection(
        CADSelectionSet(graph.source_revision.revision_id, (src_bottom,))
    )
    assert len(transported.selectors) == 2

    created_faces = [
        sel
        for sel in _all_selectors(graph.target_revision, kind="face")
        if graph.resolve_preimage(sel).status is AssociationStatus.NO_PREIMAGE
        and graph.resolve_preimage(sel).relation == "created"
    ]
    assert len(created_faces) == 1

    # 2. Open-top cylinder shell: bottom_face resolves to 2 faces; untracked edges UNRESOLVED
    cyl = brep_cylinder(2.0, 4.0, coordinate_contract=_si())
    caps = _axisymmetric_caps(cyl)
    cyl_bot, cyl_top = caps[0][1], caps[1][1]
    res_cyl = brep_shell(cyl, removed_faces=(cyl_top,), thickness=0.3)
    assert res_cyl.status == "certified" and res_cyl.association_graph is not None
    c_graph = res_cyl.association_graph
    src_cbot = _find_selector(
        cyl, c_graph.source_revision, kind="face", entity_id=cyl_bot
    )
    res_cbot = c_graph.resolve_target(src_cbot)
    assert res_cbot.status is AssociationStatus.MULTIPLE
    assert len(res_cbot.candidate_selectors) == 2
    src_edges = _all_selectors(c_graph.source_revision, kind="edge")
    assert any(
        c_graph.resolve_target(sel).status is AssociationStatus.UNRESOLVED
        for sel in src_edges
    )

    # 3. Thickened planar sheet: sheet face () resolves to 2 solid faces under ("solid-0",)
    sheet = brep_planar_face(
        PlanarProfile(
            ProfilePlane((0.0, 0.0, 0.0)),
            ProfileLoop.polygon(
                np.asarray(
                    ((0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)), dtype=np.float64
                )
            ),
        ),
        coordinate_contract=_si(),
    )
    res_th = brep_thicken(sheet, 0.4, direction="outward")
    assert res_th.status == "certified" and res_th.association_graph is not None
    t_graph = res_th.association_graph
    src_sheet_face = _find_selector(
        sheet, t_graph.source_revision, kind="face", entity_id=sheet.face_ids[0]
    )
    res_sf = t_graph.resolve_target(src_sheet_face)
    assert res_sf.status is AssociationStatus.MULTIPLE
    assert len(res_sf.candidate_selectors) == 2
    t_created = [
        sel
        for sel in _all_selectors(t_graph.target_revision, kind="face")
        if t_graph.resolve_preimage(sel).status is AssociationStatus.NO_PREIMAGE
        and t_graph.resolve_preimage(sel).relation == "created"
    ]
    assert len(t_created) == 4


def test_shell_per_face_sphere_torus_round_cyl_cone_oblique_and_trimmed_bspline() -> None:
    """Per-face sphere/torus, round cyl, cone, oblique, and trimmed B-spline."""
    # 1. Sphere per_face_thickness overrides global thickness (R=2, global=0.5, override=0.25 -> r_in=1.75)
    sphere = brep_sphere(2.0, coordinate_contract=_si())
    res_sp = brep_shell(
        sphere,
        removed_faces=(),
        thickness=0.5,
        per_face_thickness={sphere.face_ids[0]: 0.25},
    )
    assert res_sp.status == "certified", res_sp.reason
    assert res_sp.model is not None
    assert len(res_sp.model.geometry.shell_faces) == 2
    sp_radii = _axisymmetric_circle_radii(res_sp.model)
    np.testing.assert_allclose(sp_radii, (1.75, 2.0), rtol=0.0, atol=1.0e-12)

    # 2. Torus per_face_thickness overrides global thickness (R=3, r=1, global=0.5, override=0.25 -> r_in=0.75)
    torus = brep_torus(3.0, 1.0, coordinate_contract=_si())
    res_tor = brep_shell(
        torus,
        removed_faces=(),
        thickness=0.5,
        per_face_thickness={torus.face_ids[0]: 0.25},
    )
    assert res_tor.status == "certified", res_tor.reason
    assert res_tor.model is not None
    assert len(res_tor.model.geometry.shell_faces) == 2
    tor_minor = _axisymmetric_circle_radii(res_tor.model)
    np.testing.assert_allclose(tor_minor, (0.75, 1.0), rtol=0.0, atol=1.0e-12)

    # 3. Cylinder corner_mode="round", direction="outward" (closed & open cup) -> exact Minkowski vol!
    r_c, h_c, t_c = 2.0, 4.0, 0.3
    cyl = brep_cylinder(r_c, h_c, coordinate_contract=_si())
    top_c = _axisymmetric_caps(cyl)[1][1]
    res_rc_closed = brep_shell(
        cyl,
        removed_faces=(),
        thickness=t_c,
        corner_mode="round",
        direction="outward",
    )
    assert res_rc_closed.status == "certified", res_rc_closed.reason
    assert res_rc_closed.model is not None
    mp_rc = brep_mass_properties(res_rc_closed.model, relative_tolerance=1.0e-2)
    assert mp_rc.status == ("certified",)
    expected_rc_closed = (
        math.pi * ((r_c + t_c) ** 2 - r_c**2) * h_c
        + 2.0 * math.pi * (r_c**2) * t_c
        + (math.pi**2) * r_c * (t_c**2)
        + (4.0 / 3.0) * math.pi * (t_c**3)
    )
    np.testing.assert_allclose(float(mp_rc.volume[0]), expected_rc_closed, rtol=1.0e-2)

    res_rc_cup = brep_shell(
        cyl,
        removed_faces=(top_c,),
        thickness=t_c,
        corner_mode="round",
        direction="outward",
    )
    assert res_rc_cup.status == "certified", res_rc_cup.reason
    assert res_rc_cup.model is not None
    mp_cup = brep_mass_properties(res_rc_cup.model, relative_tolerance=1.0e-2)
    assert mp_cup.status == ("certified",)
    expected_rc_cup = (
        math.pi * ((r_c + t_c) ** 2 - r_c**2) * h_c
        + math.pi * (r_c**2) * t_c
        + 0.5 * (math.pi**2) * r_c * (t_c**2)
        + (2.0 / 3.0) * math.pi * (t_c**3)
    )
    np.testing.assert_allclose(float(mp_cup.volume[0]), expected_rc_cup, rtol=1.0e-2)

    # 4. True cone (r_top=0) outward apex extends sharply without truncation; inward open-bottom works!
    r_cone, h_cone, t_cone = 2.0, 4.0, 0.3
    true_cone = brep_cone(r_cone, 0.0, h_cone, coordinate_contract=_si())
    cone_bot = _axisymmetric_caps(true_cone)[0][1]
    slant = math.hypot(r_cone, h_cone)

    res_cone_out = brep_shell(
        true_cone, removed_faces=(), thickness=t_cone, direction="outward"
    )
    assert res_cone_out.status == "certified", res_cone_out.reason
    assert res_cone_out.model is not None
    z_apex_expected = h_cone + t_cone * slant / r_cone
    z_pts_cone = np.asarray(res_cone_out.model.geometry.vertex_points, dtype=np.float64)[
        :, 2
    ]
    np.testing.assert_allclose(float(z_pts_cone.max()), z_apex_expected, rtol=1.0e-6)
    mp_co = brep_mass_properties(res_cone_out.model, relative_tolerance=1.0e-3)
    assert mp_co.status == ("certified",)
    h_out_tot = z_apex_expected + t_cone
    r_out_bot = h_out_tot * (r_cone / h_cone)
    expected_co = (math.pi / 3.0) * (r_out_bot**2 * h_out_tot - r_cone**2 * h_cone)
    np.testing.assert_allclose(float(mp_co.volume[0]), expected_co, rtol=1.0e-3)

    res_cone_in_open = brep_shell(
        true_cone, removed_faces=(cone_bot,), thickness=t_cone, direction="inward"
    )
    assert res_cone_in_open.status == "certified", res_cone_in_open.reason
    assert res_cone_in_open.model is not None
    mp_ci = brep_mass_properties(res_cone_in_open.model, relative_tolerance=1.0e-3)
    assert mp_ci.status == ("certified",)
    h_in_tot = h_cone - t_cone * slant / r_cone
    r_in_bot = h_in_tot * (r_cone / h_cone)
    expected_ci = (math.pi / 3.0) * (r_cone**2 * h_cone - r_in_bot**2 * h_in_tot)
    np.testing.assert_allclose(float(mp_ci.volume[0]), expected_ci, rtol=1.0e-3)

    # 5. Oblique circular cylinder MUST refuse (unsupported), never silently flatten!
    oblique_cyl = brep_extrusion(
        PlanarProfile(ProfilePlane((0.0, 0.0, 0.0)), ProfileLoop.circle((0.0, 0.0), 1.0)),
        (0.5, 0.0, 2.0),
        coordinate_contract=_si(),
    )
    res_ob = brep_shell(oblique_cyl, removed_faces=(), thickness=0.2)
    assert res_ob.status == "unsupported"
    assert res_ob.model is None

    # 6. Planar sheet with trimmed [0.25, 0.75] BSplineCurve boundary -> exact trimmed area * t!
    bsp_2d = BSplineCurve(
        np.asarray(((0.0, 0.0), (2.0, 0.0), (4.0, 0.0)), dtype=np.float64),
        np.ones((3,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    bsp_3d = BSplineCurve(
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (4.0, 0.0, 0.0)), dtype=np.float64),
        np.ones((3,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    pb = _Builder()
    vp0 = pb.vertex((1.0, 0.0, 0.0))
    vp1 = pb.vertex((3.0, 0.0, 0.0))
    vp2 = pb.vertex((3.0, 2.0, 0.0))
    vp3 = pb.vertex((1.0, 2.0, 0.0))
    ep0 = pb.edge(bsp_3d, 0.25, 0.75, vp0, vp1)
    ep1 = pb.edge(LineCurve((3.0, 0.0, 0.0), (0.0, 2.0, 0.0)), 0.0, 1.0, vp1, vp2)
    ep2 = pb.edge(LineCurve((3.0, 2.0, 0.0), (-2.0, 0.0, 0.0)), 0.0, 1.0, vp2, vp3)
    ep3 = pb.edge(LineCurve((1.0, 2.0, 0.0), (0.0, -2.0, 0.0)), 0.0, 1.0, vp3, vp0)
    pb.face(
        PlanePatch((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        np.asarray(((1.0, 0.0), (3.0, 2.0)), dtype=np.float64),
        1,
        "trimmed_bsp_sheet",
        [
            [
                pb.coedge(ep0, 1, bsp_2d),
                pb.coedge(ep1, 1, LineCurve((3.0, 0.0), (0.0, 2.0))),
                pb.coedge(ep2, 1, LineCurve((3.0, 2.0), (-2.0, 0.0))),
                pb.coedge(ep3, 1, LineCurve((1.0, 2.0), (0.0, -2.0))),
            ]
        ],
    )
    pg, pp, pbounds, porients, ptags, ptrims = pb.geometry(solid=False)
    trimmed_sheet = assemble_brep_model(
        pg,
        pp,
        pbounds,
        porients,
        ptags,
        coordinate_contract=_si(),
        source_id="test-trimmed-bspline-sheet",
        trim_domains=ptrims,
    )
    res_trim = brep_thicken(trimmed_sheet, 0.5, direction="outward")
    assert res_trim.status == "certified", res_trim.reason
    assert res_trim.model is not None
    # Trimmed [0.25, 0.75] BSplineCurve spans x in [1, 3] (NOT untrimmed [0, 4])!
    v_trim = np.asarray(res_trim.model.geometry.vertex_points, dtype=np.float64)
    np.testing.assert_allclose(
        (float(v_trim[:, 0].min()), float(v_trim[:, 0].max())), (1.0, 3.0), atol=1.0e-12
    )
    np.testing.assert_allclose(
        (float(v_trim[:, 1].min()), float(v_trim[:, 1].max())), (0.0, 2.0), atol=1.0e-12
    )
    np.testing.assert_allclose(
        (float(v_trim[:, 2].min()), float(v_trim[:, 2].max())), (0.0, 0.5), atol=1.0e-12
    )
    bsp_edges = [c for c in res_trim.model.geometry.curves if isinstance(c, BSplineCurve)]
    assert bsp_edges
    for bsp_edge in bsp_edges:
        xs = np.asarray(bsp_edge.control_points, dtype=np.float64)[:, 0]
        np.testing.assert_allclose(
            (float(xs.min()), float(xs.max())), (1.0, 3.0), atol=1.0e-12
        )
