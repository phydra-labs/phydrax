#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _min_pair_dist(points: np.ndarray) -> float:
    n = points.shape[0]
    if n < 2:
        return math.inf
    diff = points[:, None, :] - points[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(np.min(d2)))


def _central_fd_scalar(fn: object, x: jax.Array, eps: float = 1.0e-6) -> float:
    assert callable(fn)
    fp = float(np.asarray(fn(x + eps)))
    fm = float(np.asarray(fn(x - eps)))
    return (fp - fm) / (2.0 * eps)


def _central_fd_array(fn: object, x: jax.Array, eps: float = 1.0e-6) -> np.ndarray:
    assert callable(fn)
    yp = np.asarray(fn(x + eps), dtype=np.float64)
    ym = np.asarray(fn(x - eps), dtype=np.float64)
    return (yp - ym) / (2.0 * eps)


@pytest.mark.strict_jax
@pytest.mark.parametrize("radial_map", ["disk-v0", "hemisphere-v1"])
@pytest.mark.parametrize("symmetry_order", [1, 2, 3, 4])
def test_symmetric_ringed_cap_samples_separation_floor_and_symmetry(
    radial_map: str, symmetry_order: int
) -> None:
    radius = 1.2
    spacing = 0.25
    ratio = 0.35
    refs, weights = phx.geometry.symmetric_ringed_cap_samples(
        radius,
        spacing,
        cap_separation_ratio=ratio,
        symmetry_order=symmetry_order,
        radial_map=radial_map,  # ty: ignore[invalid-argument-type]
    )
    assert refs.ndim == 2 and refs.shape[1] == 2
    assert weights.shape == (refs.shape[0],)
    assert np.all(weights > 0.0)
    np.testing.assert_allclose(float(np.sum(weights)), 1.0, atol=1.0e-14)

    theta = 2.0 * math.pi * refs[:, 0]
    if radial_map == "disk-v0":
        r = radius * np.sqrt(refs[:, 1])
        pts = np.stack((r * np.cos(theta), r * np.sin(theta), np.zeros_like(r)), axis=-1)
    else:
        v = refs[:, 1]
        sin_c = np.sqrt(np.maximum(1.0 - v * v, 0.0))
        pts = radius * np.stack(
            (sin_c * np.cos(theta), sin_c * np.sin(theta), v), axis=-1
        )

    min_sep = _min_pair_dist(pts)
    assert min_sep >= ratio * spacing - 1.0e-12
    # Rotational symmetry keeps lateral weighted centroid at (0, 0)
    centroid_xy = np.sum(weights[:, None] * pts[:, :2], axis=0)
    np.testing.assert_allclose(centroid_xy, [0.0, 0.0], atol=1.0e-13)


@pytest.mark.strict_jax
def test_assign_voronoi_cells_and_empty_cell_refusal() -> None:
    quad = np.asarray(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [1.1, 0.0, 0.0]],
        dtype=np.float64,
    )
    nodes_ok = np.asarray([[0.05, 0.0, 0.0], [1.05, 0.0, 0.0]], dtype=np.float64)
    assigned = phx.geometry.assign_voronoi_cells(quad, nodes_ok)
    np.testing.assert_array_equal(assigned, [0, 0, 1, 1])

    # Third node far away owns zero quadrature points -> must refuse with ValueError
    nodes_empty = np.asarray(
        [[0.05, 0.0, 0.0], [1.05, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float64
    )
    with pytest.raises(ValueError, match="empty cell"):
        phx.geometry.assign_voronoi_cells(quad, nodes_empty)


@pytest.mark.strict_jax
def test_farthest_point_lloyd_nodes_determinism_and_min_separation() -> None:
    # Regular grid on unit sphere
    u = np.linspace(0.0, 1.0, 32, endpoint=False)
    v = np.linspace(0.05, 0.95, 16)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    az = 2.0 * math.pi * uu.reshape(-1)
    z = 1.0 - 2.0 * vv.reshape(-1)
    rad = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    pts = np.stack((rad * np.cos(az), rad * np.sin(az), z), axis=-1)
    wts = np.full((pts.shape[0],), 4.0 * math.pi / pts.shape[0], dtype=np.float64)

    idx_a, asg_a = phx.geometry.farthest_point_lloyd_nodes(
        pts, wts, 48, min_separation=0.2
    )
    idx_b, asg_b = phx.geometry.farthest_point_lloyd_nodes(
        pts, wts, 48, min_separation=0.2
    )
    np.testing.assert_array_equal(idx_a, idx_b)
    np.testing.assert_array_equal(asg_a, asg_b)
    assert _min_pair_dist(pts[idx_a]) >= 0.2 - 1.0e-12
    assert np.all(np.bincount(asg_a, minlength=idx_a.shape[0]) > 0)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "mode",
    ["parametric-rings", "quasi-uniform-voronoi", "separated-quadrature"],
    ids=["parametric", "voronoi", "separated"],
)
def test_surface_quadrature_plan_all_modes_on_capsule_and_helical_screw(
    mode: phx.geometry.SurfaceDiscretizationMode,
) -> None:
    shapes = (
        phx.geometry.Capsule(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.6, 0.5, feature_id="cap"
        ).compile(),
        phx.geometry.HelicalScrew(0.6, 2.0, 1.0, 0.25, 3, feature_id="screw").compile(),
        phx.geometry.Cylinder(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.8), 0.5, feature_id="cyl"
        ).compile(),
        phx.geometry.Ellipsoid(
            (0.1, -0.2, 0.3), (0.8, 0.6, 0.9), feature_id="ell"
        ).compile(),
    )
    spacing = 0.35
    ratio = 0.3
    plan = phx.geometry.SurfaceQuadraturePlan(
        spacing=spacing,
        mode=mode,
        quadrature_refinement=3,
        cap_separation_ratio=ratio,
        chunk_size=64,
        contact_group_count=8,
    )
    for geom in shapes:
        prepared = plan.prepare(geom)
        evaluated = jax.jit(lambda g, p=prepared: p.evaluate(g))(geom)

        # Separation floor and non-empty Voronoi cells
        if mode != "parametric-rings" or geom.boundary_atlas.num_charts <= 3:
            assert prepared.min_pair_separation >= ratio * spacing - 1.0e-10
        assert jnp.all(evaluated.cell_areas > 0.0)
        assert evaluated.force_points.shape == (prepared.num_force_nodes, 3)
        assert evaluated.force_normals.shape == (prepared.num_force_nodes, 3)
        assert evaluated.quad_points.shape == (prepared.num_quad_points, 3)
        assert evaluated.quad_weights.shape == (prepared.num_quad_points,)
        if mode == "separated-quadrature":
            assert prepared.num_quad_points > prepared.num_force_nodes

        # Total area accuracy vs exact boundary_measure
        np.testing.assert_allclose(
            float(evaluated.total_area),
            float(geom.boundary_measure),
            rtol=0.05,
        )
        np.testing.assert_allclose(
            float(jnp.sum(evaluated.cell_areas)),
            float(evaluated.total_area),
            rtol=1.0e-13,
        )

        # Unit normals and points lie on boundary
        np.testing.assert_allclose(
            np.linalg.norm(np.asarray(evaluated.force_normals), axis=-1),
            1.0,
            atol=1.0e-12,
        )
        boundary_err = jax.jit(
            lambda pts, g=geom: jnp.max(jnp.abs(g.boundary_field(pts)))
        )(evaluated.force_points)
        assert float(boundary_err) < 1.0e-9

        # Bounded lax.scan assembly over fixed-width chunks reproduces cell_areas & cell_centroids
        def scan_body(
            carry: tuple[jax.Array, jax.Array],
            chunk: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[tuple[jax.Array, jax.Array], None]:
            areas_acc, mom_acc = carry
            c_pts, c_wts, c_slots, c_valid = chunk
            safe_slots = jnp.where(c_valid, c_slots, jnp.zeros_like(c_slots))
            w_masked = jnp.where(c_valid, c_wts, jnp.zeros_like(c_wts))
            areas_acc = areas_acc.at[safe_slots].add(w_masked)
            mom_acc = mom_acc.at[safe_slots].add(w_masked[:, None] * c_pts)
            return (areas_acc, mom_acc), None

        init_carry = (
            jnp.zeros((prepared.num_force_nodes,), dtype=jnp.float64),
            jnp.zeros((prepared.num_force_nodes, 3), dtype=jnp.float64),
        )
        (scan_areas, scan_moms), _ = jax.lax.scan(
            scan_body,
            init_carry,
            (
                evaluated.chunk_points,
                evaluated.chunk_weights,
                prepared.chunk_slots,
                prepared.chunk_valid,
            ),
        )
        np.testing.assert_allclose(
            np.asarray(scan_areas), np.asarray(evaluated.cell_areas), rtol=1.0e-13
        )
        np.testing.assert_allclose(
            np.asarray(scan_moms / scan_areas[:, None]),
            np.asarray(evaluated.cell_centroids),
            rtol=1.0e-13,
        )

        # Contact groups and convex hull pruning validity
        assert 1 <= len(prepared.contact_groups) <= 8
        assert all(len(group) >= 1 for group in prepared.contact_groups)
        cand = np.asarray(prepared.convex_hull_candidates)
        assert cand.ndim == 1 and cand.size >= 1
        assert np.all((cand >= 0) & (cand < prepared.num_force_nodes))
        assert np.array_equal(cand, np.unique(cand))


def test_surface_quadrature_plan_on_trimmed_sphere_atlas() -> None:
    sphere = phx.geometry.Sphere((0.1, -0.2, 0.3), 0.8, feature_id="sph").compile()
    plan = phx.geometry.SurfaceQuadraturePlan(
        spacing=0.35,
        mode="separated-quadrature",
        quadrature_refinement=3,
        cap_separation_ratio=0.3,
        chunk_size=64,
        contact_group_count=8,
    )
    prepared = plan.prepare(sphere)
    evaluated = jax.jit(lambda g: prepared.evaluate(g))(sphere)
    assert prepared.min_pair_separation >= 0.3 * 0.35 - 1.0e-10
    assert jnp.all(evaluated.cell_areas > 0.0)
    np.testing.assert_allclose(
        float(evaluated.total_area), float(sphere.boundary_measure), rtol=1.0e-10
    )
    assert (
        float(jnp.max(jnp.abs(sphere.signed_distance(evaluated.force_points)))) < 1.0e-11
    )


@pytest.mark.strict_jax
def test_surface_discretization_exact_determinism() -> None:
    screw = phx.geometry.HelicalScrew(0.7, 2.4, 1.2, 0.3, 3, feature_id="det").compile()
    plan = phx.geometry.SurfaceQuadraturePlan(
        spacing=0.35,
        mode="separated-quadrature",
        quadrature_refinement=3,
        cap_separation_ratio=0.3,
        chunk_size=64,
        contact_group_count=12,
    )
    prep_a = plan.prepare(screw)
    prep_b = plan.prepare(screw)

    assert prep_a.prepared_id == prep_b.prepared_id
    assert prep_a.contact_groups == prep_b.contact_groups
    np.testing.assert_array_equal(
        np.asarray(prep_a.force_chart_indices), np.asarray(prep_b.force_chart_indices)
    )
    np.testing.assert_array_equal(
        np.asarray(prep_a.force_reference_coords),
        np.asarray(prep_b.force_reference_coords),
    )
    np.testing.assert_array_equal(
        np.asarray(prep_a.quad_chart_indices), np.asarray(prep_b.quad_chart_indices)
    )
    np.testing.assert_array_equal(
        np.asarray(prep_a.quad_reference_coords), np.asarray(prep_b.quad_reference_coords)
    )
    np.testing.assert_array_equal(
        np.asarray(prep_a.quad_reference_weights),
        np.asarray(prep_b.quad_reference_weights),
    )
    np.testing.assert_array_equal(
        np.asarray(prep_a.chunk_slots), np.asarray(prep_b.chunk_slots)
    )
    np.testing.assert_array_equal(
        np.asarray(prep_a.convex_hull_candidates),
        np.asarray(prep_b.convex_hull_candidates),
    )


@pytest.mark.strict_jax
def test_surface_discretization_smooth_jacfwd_wrt_geometry_parameters() -> None:
    screw = phx.geometry.HelicalScrew(
        0.8, 2.5, 1.1, 0.25, 3, feature_id="diff-screw"
    ).compile()
    plan = phx.geometry.SurfaceQuadraturePlan(
        spacing=0.45,
        mode="separated-quadrature",
        quadrature_refinement=3,
        cap_separation_ratio=0.3,
        chunk_size=64,
        contact_group_count=8,
    )
    prepared = plan.prepare(screw)

    for param_name in ("radius", "length", "modulation", "normalized_wavenumber"):
        pid = phx.geometry.ParameterId("diff-screw", param_name)
        idx = screw.schema.index(pid)
        val0 = screw.state.values[idx]

        def eval_at(
            val: jax.Array, param_idx: int = idx
        ) -> phx.geometry.EvaluatedSurfaceDiscretization:
            updated = screw.with_state(screw.state.replace_at(param_idx, val))
            return prepared.evaluate(updated)

        eval_at_jit = jax.jit(eval_at)
        d_eval = jax.jit(jax.jacfwd(eval_at))(val0)
        assert np.all(np.isfinite(np.asarray(d_eval.force_points)))
        assert np.all(np.isfinite(np.asarray(d_eval.force_normals)))
        assert np.all(np.isfinite(np.asarray(d_eval.cell_areas)))
        assert np.all(np.isfinite(np.asarray(d_eval.cell_centroids)))
        assert np.all(np.isfinite(np.asarray(d_eval.quad_points)))
        assert np.all(np.isfinite(np.asarray(d_eval.quad_weights)))

        fd_area = _central_fd_scalar(lambda v, fn=eval_at_jit: fn(v).total_area, val0)
        np.testing.assert_allclose(
            float(d_eval.total_area), fd_area, rtol=1.0e-6, atol=1.0e-6
        )
        fd_pts = _central_fd_array(lambda v, fn=eval_at_jit: fn(v).force_points, val0)
        np.testing.assert_allclose(
            np.asarray(d_eval.force_points), fd_pts, rtol=1.0e-5, atol=1.0e-6
        )
        fd_nrm = _central_fd_array(lambda v, fn=eval_at_jit: fn(v).force_normals, val0)
        np.testing.assert_allclose(
            np.asarray(d_eval.force_normals), fd_nrm, rtol=1.0e-4, atol=1.0e-5
        )
        fd_cell_a = _central_fd_array(lambda v, fn=eval_at_jit: fn(v).cell_areas, val0)
        np.testing.assert_allclose(
            np.asarray(d_eval.cell_areas), fd_cell_a, rtol=1.0e-5, atol=1.0e-6
        )

    # Also check smooth jacfwd on Capsule (hemispherical polar caps!)
    cap = phx.geometry.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.8, 0.6, feature_id="diff-cap"
    ).compile()
    prep_cap = plan.prepare(cap)
    r_idx = cap.schema.index(phx.geometry.ParameterId("diff-cap", "radius"))
    r0 = cap.state.values[r_idx]

    def eval_cap(val: jax.Array) -> phx.geometry.EvaluatedSurfaceDiscretization:
        return prep_cap.evaluate(cap.with_state(cap.state.replace_at(r_idx, val)))

    eval_cap_jit = jax.jit(eval_cap)
    d_cap = jax.jit(jax.jacfwd(eval_cap))(r0)
    assert np.all(np.isfinite(np.asarray(d_cap.force_normals)))
    fd_cap_area = _central_fd_scalar(lambda v: eval_cap_jit(v).total_area, r0)
    np.testing.assert_allclose(
        float(d_cap.total_area), fd_cap_area, rtol=1.0e-6, atol=1.0e-6
    )


@pytest.mark.strict_jax
def test_nonpolar_chart_edge_normal_is_not_pole_averaged_on_helical_screw() -> None:
    screw = phx.geometry.HelicalScrew(
        0.6, 2.0, 1.0, 0.25, 3, feature_id="screw-edge-nrm"
    ).compile()
    plan = phx.geometry.SurfaceQuadraturePlan(
        spacing=0.4,
        mode="parametric-rings",
        cap_separation_ratio=0.3,
        chunk_size=64,
        contact_group_count=8,
    )
    prepared = plan.prepare(screw)
    assert prepared.chart_pole_v0 == (False, True, True)
    assert prepared.chart_pole_v1 == (False, False, False)

    # Probe chart 0 (lateral, non-polar) at v = 1e-8 and chart 1 (minus cap pole) at v = 0.0.
    probe_charts = prepared.force_chart_indices.at[0].set(0).at[1].set(1)
    probe_refs = (
        prepared.force_reference_coords.at[0]
        .set(jnp.asarray([0.2, 1.0e-8], dtype=jnp.float64))
        .at[1]
        .set(jnp.asarray([0.2, 0.0], dtype=jnp.float64))
    )
    prepared_probe = eqx.tree_at(
        lambda p: (p.force_chart_indices, p.force_reference_coords),
        prepared,
        (probe_charts, probe_refs),
    )
    evaluated = jax.jit(lambda g: prepared_probe.evaluate(g))(screw)

    atlas = screw.boundary_atlas
    expected_lat = atlas.frame(
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([[0.2, 1.0e-8]], dtype=jnp.float64),
    ).normal[0]
    np.testing.assert_allclose(
        np.asarray(evaluated.force_normals[0]),
        np.asarray(expected_lat),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(evaluated.force_normals[1]),
        np.asarray([-1.0, 0.0, 0.0], dtype=np.float64),
        atol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_symmetric_ringed_cap_samples_hemisphere_falls_back_to_pole_when_one_ring_violates_dmin() -> (
    None
):
    # arc_radius = 0.5*pi*1.0 ~= 1.5708, d_min = 1.02 -> max_rings = 1,
    # yet single-ring chord from pole is 2 * 1.0 * sin(pi / 6) = 1.0 < 1.02.
    refs, weights = phx.geometry.symmetric_ringed_cap_samples(
        1.0,
        2.04,
        cap_separation_ratio=0.5,
        radial_map="hemisphere-v1",
    )
    np.testing.assert_array_equal(refs, np.asarray([[0.5, 1.0]], dtype=np.float64))
    np.testing.assert_array_equal(weights, np.asarray([1.0], dtype=np.float64))
