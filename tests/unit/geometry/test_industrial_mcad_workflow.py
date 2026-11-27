#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase 4 Exit Gate: multi-stage industrial MCAD recipes -> native P1/P2 meshing + 3D FEA."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._meshcore import cad_mesh_solid, MeshcoreStatus
from phydrax.geometry import MeshingDomain
from phydrax.geometry.brep import (
    BlendRadiusLaw,
    boolean_brep,
    brep_box,
    brep_corner_blend,
    brep_cylinder,
    brep_defeature_faces,
    brep_draft,
    brep_fillet,
    brep_loft,
    brep_mass_properties,
    brep_move_faces,
    brep_normal_ranges,
    brep_offset_faces,
    brep_sheet_flange,
    brep_shell,
    brep_sweep,
    brep_unfold,
    BRepDraftSpec,
    BRepEntityId,
    BRepLoftSpec,
    BRepModel,
    BRepSweepSpec,
    BSplineCurve,
    CertifiedApproximationPolicy,
    CircleCurve,
    DraftNeutralPlane,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
    SheetMetalBendSpec,
)
from phydrax.geometry.brep._differentiable import _FixedTopologyBRepKernel
from phydrax.interchange import (
    CadImportPolicy,
    read_step,
    write_step,
)
from phydrax.meshing.providers._native_cad_bundle import cad_geometry_bundle


pytestmark = pytest.mark.meshcore

_APPROX_POLICY = CertifiedApproximationPolicy(
    mode="certified_bounded",
    position_tolerance=1.0e-3,
    angular_tolerance=1.0e-2,
    required_continuity="G1",
)


def _rect_profile(z: float, half_x: float, half_y: float) -> PlanarProfile:
    pts = np.asarray(
        [
            [-half_x, -half_y],
            [half_x, -half_y],
            [half_x, half_y],
            [-half_x, half_y],
        ],
        dtype=np.float64,
    )
    return PlanarProfile(
        ProfilePlane(origin=(0.0, 0.0, z)),
        ProfileLoop.polygon(pts),
    )


def _corner_edges_at_origin(model: BRepModel) -> tuple[BRepEntityId, ...]:
    verts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    origin_vid = int(np.argmin(np.linalg.norm(verts, axis=1)))
    ids = [
        model.edge_ids[e]
        for e, (v0, v1) in enumerate(model.geometry.edge_vertices)
        if v0 == origin_vid or v1 == origin_vid
    ]
    assert len(ids) == 3
    return tuple(ids)


def _face_z_range(model: BRepModel, face_index: int) -> tuple[float, float]:
    box = np.asarray(
        model.patches[face_index].bounding_box(
            np.asarray(model.parameter_bounds[face_index])
        ),
        dtype=np.float64,
    )
    return float(box[0, 2]), float(box[1, 2])


def test_industrial_bracket_boolean_step_corner_blend_mesh_and_3d_fea(
    tmp_path: Path,
) -> None:
    """Multi-stage bracket: Boolean + STEP round-trip + defeature + 3-edge corner + P2 mesh + 3D FEA."""
    contract = phx.SpatialCoordinateContract.si()

    # 1. Author stepped bracket via Boolean union + rectangular mounting slot difference
    base = brep_box((0.0, 0.0, 0.0), (2.0, 1.5, 0.75), coordinate_contract=contract)
    boss = brep_box((0.5, 0.25, 0.5), (1.5, 1.25, 1.25), coordinate_contract=contract)
    unioned = boolean_brep(base, boss, "union")
    assert unioned.model is not None

    slot = brep_box((0.75, 0.5, -0.25), (1.25, 1.0, 1.5), coordinate_contract=contract)
    bracket = boolean_brep(unioned.model, slot, "difference")
    assert bracket.model is not None

    mp_bracket = brep_mass_properties(bracket.model, relative_tolerance=1.0e-5)
    assert mp_bracket.status == ("certified",)
    expected_vol = (2.0 * 1.5 * 0.75 + 1.0 * 1.0 * 0.5) - (0.5 * 0.5 * 1.25)
    vol_bracket = float(np.asarray(mp_bracket.volume, dtype=np.float64)[0])
    assert abs(vol_bracket - expected_vol) < 1.0e-6

    # Also verify non-dyadic offset cylinder chained Boolean produces a watertight 1-solid B-Rep
    cyl_hole = brep_cylinder(
        0.2,
        1.75,
        base_center=(1.0, 0.75, -0.25),
        axis=(0.0, 0.0, 1.0),
        coordinate_contract=contract,
    )
    cyl_bracket = boolean_brep(unioned.model, cyl_hole, "difference")
    assert cyl_bracket.model.topology.num_solids == 1

    # 2. Native C++20 STEP round-trip preserves exact volume on both planar & cylindrical parts
    step_path = tmp_path / "industrial_bracket.step"
    write_step(bracket.model, step_path, schema="AP214")
    imported = read_step(step_path, CadImportPolicy(contract), trusted_root=tmp_path)
    mp_step = brep_mass_properties(imported.model, relative_tolerance=1.0e-5)
    assert mp_step.status == ("certified",)
    assert (
        abs(float(np.asarray(mp_step.volume, dtype=np.float64)[0]) - expected_vol)
        < 1.0e-6
    )

    cyl_part = brep_cylinder(0.25, 0.75, coordinate_contract=contract)
    cyl_step = tmp_path / "cylinder_part.step"
    write_step(cyl_part, cyl_step, schema="AP214")
    cyl_imp = read_step(cyl_step, CadImportPolicy(contract), trusted_root=tmp_path)
    mp_cyl = brep_mass_properties(cyl_imp.model, relative_tolerance=1.0e-5)
    assert mp_cyl.status == ("certified",)
    expected_cyl_vol = math.pi * (0.25**2) * 0.75
    assert (
        abs(float(np.asarray(mp_cyl.volume, dtype=np.float64)[0]) - expected_cyl_vol)
        < 1.0e-5
    )

    # 3. General defeature: remove the rectangular boss back to the exact base block
    boss_faces = tuple(
        unioned.model.face_ids[f]
        for f in range(len(unioned.model.patches))
        if _face_z_range(unioned.model, f)[1] > 0.80
        and _face_z_range(unioned.model, f)[0] >= 0.74
    )
    defeatured = brep_defeature_faces(unioned.model, boss_faces, operation="boss")
    assert defeatured.status == "certified" and defeatured.model is not None
    mp_def = brep_mass_properties(defeatured.model, relative_tolerance=1.0e-6)
    assert (
        abs(float(np.asarray(mp_def.volume, dtype=np.float64)[0]) - 2.0 * 1.5 * 0.75)
        < 1.0e-6
    )

    # 4. 3-edge unequal-radius setback corner blend + JAX differentiability
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=contract)
    corner_ids = _corner_edges_at_origin(box)
    blended = brep_corner_blend(
        box,
        corner_ids,
        (0.12, 0.16, 0.20),
        corner_strategy="setback_biquintic_g1",
        approximation_policy=_APPROX_POLICY,
    )
    assert blended.status == "certified" and blended.model is not None
    assert blended.approximation_evidence is not None
    assert blended.approximation_evidence.within_policy(_APPROX_POLICY)
    mp_blend = brep_mass_properties(blended.model, relative_tolerance=1.0e-3)
    assert mp_blend.status == ("certified",)
    blend_vol = float(np.asarray(mp_blend.volume, dtype=np.float64)[0])
    assert 7.80 < blend_vol < 7.99

    assert blended.sensitivity_status == "available" and blended.source is not None
    compiled_source = blended.source.compile()
    kernel = compiled_source.kernel
    assert isinstance(kernel, _FixedTopologyBRepKernel)
    st0 = compiled_source.state
    train_idx = [i for i, spec in enumerate(st0.schema.specs) if spec.trainable]
    assert train_idx
    shapes = [np.asarray(st0.values[i]).shape for i in train_idx]
    sizes = [int(np.prod(sh)) if sh else 1 for sh in shapes]
    x0 = jnp.concatenate(
        [jnp.asarray(st0.values[i], dtype=jnp.float64).reshape((-1,)) for i in train_idx]
    )

    def _vertex_energy(x: jax.Array) -> jax.Array:
        st = st0
        off = 0
        for idx, sh, sz in zip(train_idx, shapes, sizes, strict=True):
            val = x[off : off + sz].reshape(sh) if sh else x[off]
            st = st.replace_at(idx, val)
            off += sz
        geom = kernel.realize(st).parameter_geometry
        return jnp.sum(geom.vertex_points**2)

    grad_rev = np.asarray(jax.grad(_vertex_energy)(x0), dtype=np.float64)
    grad_fwd = np.asarray(jax.jacfwd(_vertex_energy)(x0), dtype=np.float64)
    assert np.all(np.isfinite(grad_rev)) and np.all(np.isfinite(grad_fwd))
    assert float(np.max(np.abs(grad_rev - grad_fwd))) < 1.0e-9

    # 5. Native P2 curved tetrahedral CAD meshing of the 3-edge corner-blended solid
    dom = MeshingDomain.from_brep(blended.model)
    bundle = cad_geometry_bundle(dom)
    nf, nc = len(dom.patches), len(dom.curves)
    solid_p2 = cad_mesh_solid(
        bundle.model,
        np.full((nf,), 0.22, dtype=np.float64),
        np.full((nf,), 5.0e-3, dtype=np.float64),
        np.full((nc,), 5.0e-3, dtype=np.float64),
        geometry_order=2,
    )
    assert solid_p2.status == MeshcoreStatus.OK
    assert solid_p2.volume.tetrahedra.shape[0] > 0
    assert solid_p2.volume.nodes.shape[0] > 0

    # 6. Native 3D Poisson FEA solve on the meshed corner-blended MCAD solid:
    #    -Delta u = 1 in Omega, u = 0 on dOmega (verified positive interior solution)
    mesh = phx.discretization.CellMesh(
        jnp.asarray(solid_p2.volume.points, dtype=jnp.float64),
        (
            phx.discretization.CellBlock(
                "tets",
                "tetrahedron",
                jnp.asarray(solid_p2.volume.tetrahedra, dtype=jnp.int32),
            ),
        ),
    )
    prepared = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("tetrahedron", 1)
        ),
    ).prepare()

    def rhs(points: jax.Array, _args: object) -> jax.Array:
        return jnp.ones(points.shape[:-1], dtype=jnp.float64)

    form = phx.equations.FiniteElementForm(
        "mcad-3d-poisson",
        "u",
        (
            phx.equations.DiffusionAction("u", 1.0),
            phx.equations.SourceAction(
                "u", phx.equations.coefficient(rhs, coefficient_id="unit-source")
            ),
        ),
    )
    constraint = phx.discretization.dirichlet_constraint(prepared, "u")
    compiled = phx.equations.compile_finite_element_problem(
        form,
        prepared,
        constraint=constraint,
        dirichlet_values=0.0,
        execution_policy=phx.equations.FiniteElementExecutionPolicy(
            realization="matrix_free",
        ),
    )
    operator, b_vec = compiled.linear_system()
    solve_res = phx.linalg.solve(
        operator,
        b_vec,
        policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.GMRES(),
            tolerance=phx.linalg.TolerancePolicy(relative=1.0e-8, absolute=0.0),
        ),
    )
    assert bool(jnp.all(solve_res.successful))
    u_full = np.asarray(compiled.expand(solve_res.value), dtype=np.float64)
    assert np.all(np.isfinite(u_full))
    assert 0.18 < float(np.max(u_full)) < 0.25
    assert float(np.min(u_full)) >= -1.0e-8


def test_industrial_housing_loft_sweep_shell_draft_direct_and_sheet_metal() -> None:
    """End-to-end feature suite: loft, sweep, variable fillet, 3D shell, draft, direct move, sheet metal."""
    contract = phx.SpatialCoordinateContract.si()

    # 1. Multi-section tapered housing loft (certified closed solid)
    loft_res = brep_loft(
        (
            _rect_profile(0.0, 1.0, 0.8),
            _rect_profile(0.6, 0.85, 0.65),
            _rect_profile(1.2, 0.7, 0.5),
        ),
        coordinate_contract=contract,
        spec=BRepLoftSpec(closed=True, ruled=False, approximation=_APPROX_POLICY),
    )
    assert loft_res.status == "certified" and loft_res.model is not None
    assert loft_res.evidence is not None and loft_res.evidence.within_policy(
        _APPROX_POLICY
    )
    mp_loft = brep_mass_properties(loft_res.model, relative_tolerance=1.0e-3)
    assert mp_loft.status == ("certified",)
    assert float(np.asarray(mp_loft.volume, dtype=np.float64)[0]) > 2.0

    # 2. Curved guide-rail cooling duct sweep (RMF frame + regularity certificate)
    profile_circ = CircleCurve((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.15)
    spine = BSplineCurve(
        np.asarray(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.6], [0.4, 0.2, 1.2], [0.8, 0.4, 1.8]],
            dtype=np.float64,
        ),
        np.ones((4,), dtype=np.float64),
        np.asarray([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        3,
    )
    sweep_res = brep_sweep(
        profile_circ,
        spine,
        coordinate_contract=contract,
        spec=BRepSweepSpec(
            frame="rotation_minimizing",
            capped=True,
            approximation=_APPROX_POLICY,
        ),
    )
    assert sweep_res.status == "certified" and sweep_res.model is not None
    assert sweep_res.evidence is not None and sweep_res.evidence.within_policy(
        _APPROX_POLICY
    )

    # 3. Variable-radius rolling-ball fillet on an edge
    block = brep_box((0.0, 0.0, 0.0), (2.0, 1.5, 1.0), coordinate_contract=contract)
    var_fillet = brep_fillet(
        block,
        (block.edge_ids[0],),
        0.15,
        radius_law=BlendRadiusLaw.linear(0.10, 0.22),
        approximation_policy=_APPROX_POLICY,
    )
    assert var_fillet.status == "certified" and var_fillet.model is not None
    assert var_fillet.approximation_evidence is not None
    assert var_fillet.approximation_evidence.within_policy(_APPROX_POLICY)

    # 4. 3D open-top thin-walled shelling
    top_face = max(range(len(block.patches)), key=lambda f: _face_z_range(block, f)[1])
    shelled = brep_shell(
        block,
        removed_faces=(block.face_ids[top_face],),
        thickness=0.1,
    )
    assert shelled.status == "certified" and shelled.model is not None
    mp_shell = brep_mass_properties(shelled.model, relative_tolerance=1.0e-6)
    assert mp_shell.status == ("certified",)
    expected_shell_vol = 2.0 * 1.5 * 1.0 - 1.8 * 1.3 * 0.9
    assert (
        abs(float(np.asarray(mp_shell.volume, dtype=np.float64)[0]) - expected_shell_vol)
        < 1.0e-10
    )

    # 5. Mold draft with independent brep_normal_ranges manufacturability certificate
    side_faces = tuple(
        block.face_ids[f]
        for f in range(len(block.patches))
        if abs(_face_z_range(block, f)[0]) < 1.0e-9
        and abs(_face_z_range(block, f)[1] - 1.0) < 1.0e-9
    )
    draft_res = brep_draft(
        block,
        side_faces,
        BRepDraftSpec(
            (0.0, 0.0, 1.0),
            math.radians(5.0),
            DraftNeutralPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ),
    )
    assert draft_res.status == "certified" and draft_res.model is not None
    assert draft_res.draft_certified is True
    ranges = brep_normal_ranges(
        draft_res.model,
        (0.0, 0.0, 1.0),
        draft_angle=math.radians(4.9),
        angular_tolerance=1.0e-3,
    )
    by_id = {record.face_id: record for record in ranges}
    for fid in draft_res.drafted_faces:
        assert by_id[fid].status == "positive"

    # 6. Direct face move & offset preserving exact volume delta
    moved = brep_move_faces(
        block,
        (block.face_ids[top_face],),
        translation=(0.0, 0.0, 0.25),
    )
    assert moved.status == "certified" and moved.model is not None
    mp_moved = brep_mass_properties(moved.model, relative_tolerance=1.0e-6)
    assert (
        abs(float(np.asarray(mp_moved.volume, dtype=np.float64)[0]) - 2.0 * 1.5 * 1.25)
        < 1.0e-10
    )

    offset_res = brep_offset_faces(block, (block.face_ids[top_face],), 0.2)
    assert offset_res.status == "certified" and offset_res.model is not None
    mp_off = brep_mass_properties(offset_res.model, relative_tolerance=1.0e-6)
    assert (
        abs(float(np.asarray(mp_off.volume, dtype=np.float64)[0]) - 2.0 * 1.5 * 1.2)
        < 1.0e-10
    )

    # 7. Sheet-metal flange + exact K-factor flat-pattern unfolding (< 1e-12 area parity)
    sheet_blank = brep_box(
        (0.0, 0.0, 0.0), (0.20, 0.12, 0.002), coordinate_contract=contract
    )
    base_top = max(
        range(len(sheet_blank.patches)),
        key=lambda f: _face_z_range(sheet_blank, f)[1],
    )
    flange_edge = next(
        sheet_blank.edge_ids[e]
        for e, (v0, v1) in enumerate(sheet_blank.geometry.edge_vertices)
        if abs(float(sheet_blank.geometry.vertex_points[v0, 0]) - 0.20) < 1.0e-9
        and abs(float(sheet_blank.geometry.vertex_points[v1, 0]) - 0.20) < 1.0e-9
        and abs(float(sheet_blank.geometry.vertex_points[v0, 2]) - 0.002) < 1.0e-9
        and abs(float(sheet_blank.geometry.vertex_points[v1, 2]) - 0.002) < 1.0e-9
    )
    flanged = brep_sheet_flange(
        sheet_blank,
        sheet_blank.face_ids[base_top],
        flange_edge,
        SheetMetalBendSpec(
            thickness=0.002,
            inner_radius=0.004,
            flange_length=0.05,
            bend_angle=math.pi / 2.0,
            k_factor=0.42,
        ),
    )
    assert flanged.model.topology.num_solids == 1
    stationary = next(
        idx for idx, tag in enumerate(flanged.model.physical_tags) if tag == "cap:top"
    )
    unfolded = brep_unfold(
        flanged.model,
        flanged.model.face_ids[stationary],
        k_factor=0.42,
    )
    assert unfolded.flat_model.topology.num_solids == 1
    assert unfolded.area_relative_error < 1.0e-12
    expected_neutral_len = 0.20 + (0.004 + 0.42 * 0.002) * (math.pi / 2.0) + 0.05
    assert abs(float(unfolded.flat_area) - expected_neutral_len * 0.12) < 1.0e-12
