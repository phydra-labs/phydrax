#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Tests for differentiable NURBS patch splitting, quadrature, and UntrimmedAtlasParameterMap."""

from __future__ import annotations

import math
from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry import GeometryCapability
from phydrax.geometry.brep import (
    brep_box,
    brep_cylinder,
    brep_extrusion,
    brep_sphere,
    brep_torus,
    BSplineSurfacePatch,
    FixedTopologyBRepSource,
    PatchSplitStrategy,
    PlanarProfile,
    prepare_nurbs_patch_split,
    prepare_nurbs_quadrature,
    ProfileLoop,
    ProfilePlane,
    QuadratureRuleKind,
    untrim_brep_model,
    UntrimmedAtlasParameterMap,
)
from phydrax.geometry.brep._differentiable import _RealizedBSplineSurfacePatch
from phydrax.geometry.brep._nurbs_quadrature import _boehm_subinterval_matrix_1d
from phydrax.geometry.design._schema import _ParameterCollector, DesignState


_SI = SpatialCoordinateContract.si()


def test_nurbs_patch_split_strategies_preserve_exact_geometry() -> None:
    torus = brep_torus(2.0, 0.5, coordinate_contract=_SI)
    atlas = untrim_brep_model(torus)

    # 1. Uniform split: exact pointwise preservation on rational curved patches
    split_unif = prepare_nurbs_patch_split(
        atlas, splits_u=2, splits_v=2, strategy="uniform"
    )
    assert split_unif.num_children == 4 * atlas.num_patches
    child_patches = split_unif.apply_patches(atlas.patches)
    child_homs = split_unif.apply_homogeneous(atlas.homogeneous_pool)
    assert len(child_patches) == split_unif.num_children
    assert len(child_homs) == split_unif.num_children

    probe_uv = jnp.asarray(((0.25, 0.3), (0.7, 0.8)), dtype=jnp.float64)
    for c_idx in range(min(8, split_unif.num_children)):
        p_idx = split_unif.parent_patch_indices[c_idx]
        u0, u1 = split_unif.parent_u_bounds[c_idx]
        v0, v1 = split_unif.parent_v_bounds[c_idx]
        parent_uv = jnp.stack(
            (u0 + probe_uv[:, 0] * (u1 - u0), v0 + probe_uv[:, 1] * (v1 - v0)),
            axis=-1,
        )
        ref_pts = atlas.patches[p_idx].evaluate(parent_uv)
        got_pts = child_patches[c_idx].evaluate(probe_uv)
        assert float(jnp.max(jnp.linalg.norm(ref_pts - got_pts, axis=-1))) < 1.0e-13
        hom = child_homs[c_idx]
        expected_hom = jnp.concatenate(
            (
                child_patches[c_idx].control_points
                * child_patches[c_idx].weights[..., None],
                child_patches[c_idx].weights[..., None],
            ),
            axis=-1,
        )
        assert float(jnp.max(jnp.abs(hom - expected_hom))) < 1.0e-13

    # 2. Knot-span Bezier extraction on multi-span sphere patches
    sph = brep_sphere(1.2, coordinate_contract=_SI)
    sph_atlas = untrim_brep_model(sph)
    split_spans = prepare_nurbs_patch_split(sph_atlas, strategy="knot_span")
    assert split_spans.num_children >= sph_atlas.num_patches
    span_plan = prepare_nurbs_quadrature(split_spans, rule="gauss_legendre", order=6)
    span_state = span_plan.evaluate(split_spans.apply_patches(sph_atlas.patches))
    expected_area = 4.0 * math.pi * 1.2**2
    assert abs(float(span_state.surface_area) - expected_area) < 1.0e-7 * expected_area

    # 3. Area-balanced splitting allocates more children to larger faces of an elongated box
    elongated = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 8.0), coordinate_contract=_SI)
    box_atlas = untrim_brep_model(elongated)
    split_bal = prepare_nurbs_patch_split(
        box_atlas, strategy="area_balanced", target_patches=22
    )
    assert split_bal.num_children == 22
    bal_plan = prepare_nurbs_quadrature(split_bal, rule="gauss_legendre", order=3)
    bal_state = bal_plan.evaluate(split_bal.apply_patches(box_atlas.patches))
    assert abs(float(bal_state.surface_area) - (2.0 * (1.0 + 8.0 + 8.0))) < 1.0e-12
    assert float(jnp.max(bal_state.patch_areas) / jnp.min(bal_state.patch_areas)) <= 2.01

    with pytest.raises(ValueError):
        prepare_nurbs_patch_split(box_atlas, strategy="bad")  # ty: ignore[invalid-argument-type]


@pytest.mark.strict_jax
def test_boehm_split_unclamped_knots_and_collapsed_interval_refusal() -> None:
    # Unclamped uniform cubic B-spline patch: active domain is [3, 4] x [3, 4]
    ku = np.asarray((0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0), dtype=np.float64)
    kv = np.asarray((0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0), dtype=np.float64)
    ctrl = np.zeros((4, 4, 3), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            ctrl[i, j] = (float(i), float(j), 0.2 * float(i * j))
    unclamped = BSplineSurfacePatch(ctrl, np.ones((4, 4), dtype=np.float64), ku, kv, 3, 3)

    split = prepare_nurbs_patch_split(
        (unclamped,), splits_u=2, splits_v=2, strategy="uniform"
    )
    children = split.apply_patches((unclamped,))
    probe_uv = jnp.asarray(((0.2, 0.35), (0.75, 0.85)), dtype=jnp.float64)
    for c_idx, child in enumerate(children):
        u0, u1 = split.parent_u_bounds[c_idx]
        v0, v1 = split.parent_v_bounds[c_idx]
        parent_uv = jnp.stack(
            (u0 + probe_uv[:, 0] * (u1 - u0), v0 + probe_uv[:, 1] * (v1 - v0)),
            axis=-1,
        )
        ref = unclamped.evaluate(parent_uv)
        got = child.evaluate(probe_uv)
        assert float(jnp.max(jnp.linalg.norm(ref - got, axis=-1))) < 1.0e-12

    # Tiny collapsed subinterval on boundary must raise ValueError
    with pytest.raises(ValueError):
        _boehm_subinterval_matrix_1d(ku, 3, 3.0, 3.0 + 1.0e-15)


@pytest.mark.strict_jax
def test_nurbs_plan_id_and_split_id_distinguish_degrees_and_knots() -> None:
    kn1 = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    c1 = np.asarray(
        (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0))),
        dtype=np.float64,
    )
    p_deg1 = BSplineSurfacePatch(c1, np.ones((2, 2), dtype=np.float64), kn1, kn1, 1, 1)

    kn2 = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    c2 = np.asarray(
        (
            ((0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)),
            ((0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 1.0, 0.0)),
            ((1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)),
        ),
        dtype=np.float64,
    )
    p_deg2 = BSplineSurfacePatch(c2, np.ones((3, 3), dtype=np.float64), kn2, kn2, 2, 2)

    plan1 = prepare_nurbs_quadrature((p_deg1,), rule="gauss_legendre", order=3)
    plan2 = prepare_nurbs_quadrature((p_deg2,), rule="gauss_legendre", order=3)
    assert plan1.plan_id != plan2.plan_id

    split1 = prepare_nurbs_patch_split(
        (p_deg1,), splits_u=2, splits_v=1, strategy="uniform"
    )
    split2 = prepare_nurbs_patch_split(
        (p_deg2,), splits_u=2, splits_v=1, strategy="uniform"
    )
    assert split1.split_id != split2.split_id


def test_nurbs_quadrature_curvatures_midpoint_and_immersed_marker_bridge() -> None:
    radius = 1.75
    sph = brep_sphere(radius, coordinate_contract=_SI)
    sph_atlas = untrim_brep_model(sph)
    plan_gl = prepare_nurbs_quadrature(sph_atlas, rule="gauss_legendre", order=6)
    state_gl = plan_gl.evaluate(sph_atlas, compute_curvatures=True)
    assert bool(state_gl.finite)
    assert state_gl.mean_curvature is not None
    assert state_gl.gaussian_curvature is not None
    assert state_gl.max_principal_curvature is not None
    assert float(jnp.max(jnp.abs(state_gl.mean_curvature - 1.0 / radius))) < 1.0e-11
    assert (
        float(jnp.max(jnp.abs(state_gl.gaussian_curvature - 1.0 / (radius**2)))) < 1.0e-11
    )
    assert (
        float(jnp.max(jnp.abs(state_gl.max_principal_curvature - 1.0 / radius))) < 1.0e-6
    )

    box = brep_box((0.0, 0.0, 0.0), (2.0, 3.0, 4.0), coordinate_contract=_SI)
    box_atlas = untrim_brep_model(box)
    plan_mid = prepare_nurbs_quadrature(box_atlas, rule="midpoint", order=3)
    state_mid = plan_mid.evaluate(box_atlas, compute_curvatures=True)
    assert bool(state_mid.finite)
    assert abs(float(state_mid.surface_area) - 52.0) < 1.0e-12
    assert abs(float(state_mid.enclosed_volume) - 24.0) < 1.0e-12
    assert state_mid.mean_curvature is not None
    assert float(jnp.max(jnp.abs(state_mid.mean_curvature))) < 1.0e-13

    marker_plan = plan_gl.to_immersed_marker_plan()
    mat = marker_plan.materialize(sph_atlas.to_boundary_atlas(), 0.0)
    assert bool(mat.finite)
    assert (
        abs(float(jnp.sum(mat.physical_quadrature_weight)) - float(state_gl.surface_area))
        < 1.0e-11
    )

    with pytest.raises(ValueError):
        prepare_nurbs_quadrature(box_atlas, rule="simpson")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("kind", ["box", "sphere"])
def test_nurbs_quadrature_curvature_gradients_finite_on_planar_and_umbilical_surfaces(
    kind: str,
) -> None:
    model = (
        brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
        if kind == "box"
        else brep_sphere(1.5, coordinate_contract=_SI)
    )
    atlas = untrim_brep_model(model)
    plan = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=4)

    def curvature_objective(pool: jax.Array) -> jax.Array:
        st = plan.evaluate(atlas, homogeneous_pool=pool, compute_curvatures=True)
        assert st.mean_curvature is not None
        assert st.gaussian_curvature is not None
        assert st.max_principal_curvature is not None
        return (
            jnp.sum(st.mean_curvature)
            + jnp.sum(st.gaussian_curvature)
            + jnp.sum(st.max_principal_curvature)
        )

    grad = jax.grad(curvature_objective)(atlas.homogeneous_pool)
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_nurbs_quadrature_micron_scale_curvatures() -> None:
    radius = 5.0e-7
    sph = brep_sphere(radius, coordinate_contract=_SI)
    atlas = untrim_brep_model(sph)
    plan = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=6)
    state = plan.evaluate(atlas, compute_curvatures=True)
    assert bool(state.finite)
    assert state.mean_curvature is not None
    assert state.gaussian_curvature is not None
    assert state.max_principal_curvature is not None
    expected_h = 1.0 / radius
    expected_k = 1.0 / (radius**2)
    assert (
        float(jnp.max(jnp.abs(state.mean_curvature - expected_h))) < 1.0e-10 * expected_h
    )
    assert (
        float(jnp.max(jnp.abs(state.gaussian_curvature - expected_k)))
        < 1.0e-10 * expected_k
    )
    assert (
        float(jnp.max(jnp.abs(state.max_principal_curvature - expected_h)))
        < 1.0e-5 * expected_h
    )


def test_nurbs_split_and_quadrature_jax_gradients_match_finite_differences() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    plan = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=3)

    def objective(pool: jax.Array) -> jax.Array:
        st = plan.evaluate(atlas, homogeneous_pool=pool)
        return st.surface_area + 2.0 * st.enclosed_volume

    grad_ad = np.asarray(jax.grad(objective)(atlas.homogeneous_pool), dtype=np.float64)
    assert np.all(np.isfinite(grad_ad))

    base = np.asarray(atlas.homogeneous_pool, dtype=np.float64)
    eps = 1.0e-6
    for row in (0, 3, 7):
        for col in (0, 1, 2, 3):
            p_plus = base.copy()
            p_minus = base.copy()
            p_plus[row, col] += eps
            p_minus[row, col] -= eps
            fd = (
                float(objective(jnp.asarray(p_plus, dtype=jnp.float64)))
                - float(objective(jnp.asarray(p_minus, dtype=jnp.float64)))
            ) / (2.0 * eps)
            assert abs(grad_ad[row, col] - fd) <= 1.0e-6 * max(1.0, abs(fd))

    split = prepare_nurbs_patch_split(atlas, splits_u=2, splits_v=2, strategy="uniform")
    grad_split = jax.grad(
        lambda pool: sum(jnp.sum(h**2) for h in split.apply_homogeneous(pool))
    )(atlas.homogeneous_pool)
    assert bool(jnp.all(jnp.isfinite(grad_split)))


def test_untrimmed_atlas_parameter_map_and_source_only_fixed_topology_source() -> None:
    xy = ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    outer = ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    hole = ProfileLoop.polygon(((1.0, 1.0), (1.0, 3.0), (3.0, 3.0), (3.0, 1.0)))
    plate = brep_extrusion(
        PlanarProfile(xy, outer, (hole,)), (0.0, 0.0, 1.0), coordinate_contract=_SI
    )
    atlas = untrim_brep_model(plate)
    bm = atlas.to_brep_model()
    assert bm.tessellation is None

    plan = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=3)
    param_map = UntrimmedAtlasParameterMap(atlas, weight_lower_bound=1.0e-4)
    source = FixedTopologyBRepSource(bm, parameter_map=param_map, quadrature_plan=plan)
    compiled = source.compile()

    assert GeometryCapability.INTERIOR_MEASURE in compiled.kernel.capabilities
    assert GeometryCapability.BOUNDARY_MEASURE in compiled.kernel.capabilities
    assert abs(float(compiled.kernel.measure(compiled.state)) - 12.0) < 1.0e-11
    assert abs(float(compiled.kernel.boundary_measure(compiled.state)) - 48.0) < 1.0e-11

    weight_specs = [
        spec for spec in compiled.schema.specs if spec.role == "rational_weights"
    ]
    assert len(weight_specs) == 1
    assert weight_specs[0].bounds[0] == pytest.approx(1.0e-4)

    grad_vol = jax.grad(lambda st: compiled.kernel.measure(st))(compiled.state)
    grad_area = jax.grad(lambda st: compiled.kernel.boundary_measure(st))(compiled.state)
    for leaf in jax.tree.leaves(grad_vol) + jax.tree.leaves(grad_area):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    assert float(jnp.max(jnp.abs(jax.tree.leaves(grad_vol)[0]))) > 0.1


def test_untrimmed_atlas_parameter_map_active_faces_and_alignment_validation() -> None:
    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_SI)
    cyl_atlas = untrim_brep_model(cyl)
    cyl_bm = cyl_atlas.to_brep_model()
    cyl_plan = prepare_nurbs_quadrature(cyl_atlas, rule="gauss_legendre", order=4)

    subset_map = UntrimmedAtlasParameterMap(cyl_atlas, active_faces=(1,))
    assert subset_map.active_faces == (1,)
    source = FixedTopologyBRepSource(
        cyl_bm, parameter_map=subset_map, quadrature_plan=cyl_plan
    )
    compiled = source.compile()
    base_state = compiled.state

    # Compile UntrimmedAtlasParameterMap directly and verify active_faces isolation
    collector = _ParameterCollector()
    bound_map = subset_map.compile(collector, cyl_bm)
    direct_schema, direct_base = collector.finish()
    perturbed_direct_values = tuple(
        val + 0.05 if spec.role == "homogeneous_coordinates" else val
        for spec, val in zip(direct_schema.specs, direct_base.values, strict=True)
    )
    direct_pert = DesignState(direct_schema, perturbed_direct_values)
    realized_base = bound_map.realize(direct_base)
    realized_pert = bound_map.realize(direct_pert)

    active_pool: set[int] = set()
    for p_idx, face_id in enumerate(cyl_atlas.parent_face_indices):
        if face_id == 1:
            active_pool.update(
                int(x) for x in np.asarray(cyl_atlas.patch_pool_indices[p_idx]).ravel()
            )
    for p_idx in range(cyl_atlas.num_patches):
        idx_grid = np.asarray(cyl_atlas.patch_pool_indices[p_idx])
        base_patch = realized_base.patches[p_idx]
        pert_patch = realized_pert.patches[p_idx]
        assert isinstance(base_patch, _RealizedBSplineSurfacePatch)
        assert isinstance(pert_patch, _RealizedBSplineSurfacePatch)
        p_base = np.asarray(base_patch.control_points, dtype=np.float64)
        p_pert = np.asarray(pert_patch.control_points, dtype=np.float64)
        for i in range(idx_grid.shape[0]):
            for j in range(idx_grid.shape[1]):
                if int(idx_grid[i, j]) not in active_pool:
                    assert np.allclose(p_base[i, j], p_pert[i, j], atol=1.0e-14)

    def _side_uv(side: int, t: float) -> tuple[float, float]:
        if side == 0:
            return (t, 0.0)
        if side == 1:
            return (1.0, t)
        if side == 2:
            return (t, 1.0)
        return (0.0, t)

    # Adjacent patches still share identical boundary curves (watertight deformation)
    perturbed_source_values = tuple(
        val + 0.05 if spec.role == "homogeneous_coordinates" else val
        for spec, val in zip(base_state.schema.specs, base_state.values, strict=True)
    )
    perturbed_state = DesignState(base_state.schema, perturbed_source_values)
    assert bool(jnp.isfinite(compiled.kernel.boundary_measure(perturbed_state)))
    for adj in cyl_atlas.adjacencies:
        lp = realized_pert.patches[adj.left_patch]
        rp = realized_pert.patches[adj.right_patch]
        assert isinstance(lp, _RealizedBSplineSurfacePatch) and isinstance(
            rp, _RealizedBSplineSurfacePatch
        )
        t_val = 0.37
        t_right = t_val if adj.orientation_sign > 0 else (1.0 - t_val)
        p_left = lp.evaluate(
            jnp.asarray(_side_uv(adj.left_side, t_val), dtype=jnp.float64)
        )
        p_right = rp.evaluate(
            jnp.asarray(_side_uv(adj.right_side, t_right), dtype=jnp.float64)
        )
        assert float(jnp.linalg.norm(p_left - p_right)) < 1.0e-13

    # Alignment validation: non-BSpline / trimmed source model is refused by both boundaries
    with pytest.raises(ValueError):
        FixedTopologyBRepSource(cyl, parameter_map=subset_map, quadrature_plan=cyl_plan)
    box_bm = untrim_brep_model(
        brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI)
    ).to_brep_model()
    with pytest.raises(ValueError):
        FixedTopologyBRepSource(
            box_bm, parameter_map=subset_map, quadrature_plan=cyl_plan
        )
    with pytest.raises(ValueError):
        FixedTopologyBRepSource(box_bm, quadrature_plan=cyl_plan)
    with pytest.raises(ValueError):
        subset_map.compile(_ParameterCollector(), box_bm)
    with pytest.raises(ValueError):
        subset_map.compile(_ParameterCollector(), cyl)


def test_nurbs_quadrature_selectors_and_input_validation() -> None:
    assert get_args(QuadratureRuleKind) == ("gauss_legendre", "midpoint")
    assert get_args(PatchSplitStrategy) == (
        "uniform",
        "knot_span",
        "area_balanced",
    )

    box = brep_box((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI)
    atlas = untrim_brep_model(box)
    plan = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=2)

    with pytest.raises(TypeError):
        plan.evaluate(atlas, compute_curvatures=1)  # ty: ignore[invalid-argument-type]

    # Sequence branch validates patch count and control-grid shape
    with pytest.raises(ValueError):
        plan.evaluate(atlas.patches[:-1])

    bad_ctrl_patch = BSplineSurfacePatch(
        np.zeros((3, 3, 3), dtype=np.float64),
        np.ones((3, 3), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
        2,
    )
    with pytest.raises(ValueError):
        plan.evaluate((bad_ctrl_patch, *atlas.patches[1:]))


@pytest.mark.strict_jax
def test_nurbs_quadrature_and_split_strict_jax_kernels() -> None:
    kn = np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64)
    ctrl = np.asarray(
        (
            ((0.0, 0.0, 0.0), (0.0, 0.5, 0.1), (0.0, 1.0, 0.0)),
            ((0.5, 0.0, 0.1), (0.5, 0.5, 0.35), (0.5, 1.0, 0.1)),
            ((1.0, 0.0, 0.0), (1.0, 0.5, 0.1), (1.0, 1.0, 0.0)),
        ),
        dtype=np.float64,
    )
    weights = np.asarray(
        ((1.0, 1.2, 1.0), (1.2, 1.5, 1.2), (1.0, 1.2, 1.0)), dtype=np.float64
    )
    patch = BSplineSurfacePatch(ctrl, weights, kn, kn, 2, 2)
    split = prepare_nurbs_patch_split(
        (patch,), splits_u=2, splits_v=2, strategy="uniform"
    )
    children = split.apply_patches((patch,))
    plan = prepare_nurbs_quadrature(split, rule="gauss_legendre", order=4)
    state = plan.evaluate(children, compute_curvatures=True)
    assert bool(state.finite)
    assert state.mean_curvature is not None
    assert state.max_principal_curvature is not None
    assert float(state.surface_area) > 1.0

    def loss(cp: jax.Array) -> jax.Array:
        p = BSplineSurfacePatch(cp, jnp.asarray(weights, dtype=jnp.float64), kn, kn, 2, 2)
        ch = split.apply_patches((p,))
        st = plan.evaluate(ch, compute_curvatures=True)
        assert st.mean_curvature is not None and st.max_principal_curvature is not None
        return (
            st.surface_area
            + jnp.sum(st.mean_curvature)
            + jnp.sum(st.max_principal_curvature)
        )

    grad = jax.grad(loss)(jnp.asarray(ctrl, dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(grad)))
