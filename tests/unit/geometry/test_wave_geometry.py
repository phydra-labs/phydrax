#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract and scientific tests for Wave 1 wave-propagation geometry primitives.

Covers EM surface mesh conditioning, diffraction wedge topology extraction,
64-bit octahedral Morton spatial surface hashing, deterministic wave path
discovery (SBR, LoS, wedge diffraction, look-anchor stability, overflow
evidence), and Fermat stationary-path refinement with exact analytical implicit
differentiation verified against central finite differences.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization._cell_complex import PolygonalConnectivity
from phydrax.geometry import (
    _surface_hash,
    build_look_anchor_plan,
    coarsen_surface_hash,
    condition_surface_for_wave_propagation,
    condition_triangles_for_wave_propagation,
    decode_octahedral_morton_hash,
    discover_wave_paths,
    encode_octahedral_morton_hash,
    encode_surface_class_hash,
    extract_wedge_topology,
    extrude_footprint_surface,
    FermatStationPlan,
    fibonacci_sphere_directions,
    is_reserved_surface_hash,
    MeshConditioningPolicy,
    PathCandidateTopology,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    PathInteractionKind,
    PathRejectionReason,
    prepare_triangle_ray_query,
    refine_fermat_paths,
    refit_triangle_ray_geometry,
    RESERVED_CLASS_PREFIX_BITS,
    SpatialSurfaceHashConfig,
    SurfaceHashClass,
    SurfaceMetadata,
    SurfaceModel,
    TriangleRayQueryPlan,
    WedgeExtractionPolicy,
)


def _surface_metadata(source_id: str = "wave-geom-test") -> SurfaceMetadata:
    return SurfaceMetadata(
        source_id=source_id,
        source_revision="r1",
        coordinate_contract=SpatialCoordinateContract.si(),
        provenance=("wave-geometry-unit-test",),
    )


def _cube_arrays(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0), half: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    h = float(half)
    vertices = np.asarray(
        [
            [cx - h, cy - h, cz - h],
            [cx + h, cy - h, cz - h],
            [cx + h, cy + h, cz - h],
            [cx - h, cy + h, cz - h],
            [cx - h, cy - h, cz + h],
            [cx + h, cy - h, cz + h],
            [cx + h, cy + h, cz + h],
            [cx - h, cy + h, cz + h],
        ],
        dtype=np.float64,
    )
    # Outward-oriented CCW faces.
    triangles = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],  # z = -h
            [4, 5, 6],
            [4, 6, 7],  # z = +h
            [0, 1, 5],
            [0, 5, 4],  # y = -h
            [1, 2, 6],
            [1, 6, 5],  # x = +h
            [2, 3, 7],
            [2, 7, 6],  # y = +h
            [3, 0, 4],
            [3, 4, 7],  # x = -h
        ],
        dtype=np.int32,
    )
    return vertices, triangles


def _prism_arrays(interior_angle_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed triangular prism whose front edge at (0, 0, z) has exact interior angle."""
    alpha = float(interior_angle_rad)
    verts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [math.cos(alpha), math.sin(alpha), 0.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [math.cos(alpha), math.sin(alpha), 2.0],
        ],
        dtype=np.float64,
    )
    tris = np.asarray(
        [
            [0, 2, 1],  # bottom (-z)
            [3, 4, 5],  # top (+z)
            [0, 1, 4],
            [0, 4, 3],  # side along x-axis
            [1, 2, 5],
            [1, 5, 4],  # back side
            [2, 0, 3],
            [2, 3, 5],  # angled side
        ],
        dtype=np.int32,
    )
    return verts, tris


def test_mesh_conditioning_flattens_coplanar_creases_and_reports_defects() -> None:
    # 1. Perturbed coplanar quad with an extra center vertex (4 triangles on z ≈ 0):
    # slight out-of-plane jitter creates creases that must flatten to 0 spurious edges!
    pts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 1.0, 3.0e-3],  # creates ~0.003 rad crease across internal edges
        ],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
    quad_surface = SurfaceModel.from_triangles(pts, tris, _surface_metadata("quad"))

    policy_open = MeshConditioningPolicy(
        coplanar_angle_tolerance_rad=0.05,
        enforce_manifold_shell=False,
        repair_winding=True,
    )
    conditioned, evidence = condition_surface_for_wave_propagation(
        quad_surface, policy_open
    )
    assert evidence.successful
    assert evidence.merged_coplanar_region_count == 1
    assert evidence.open_boundary_edge_count == 4
    assert evidence.nonmanifold_edge_count == 0
    assert evidence.t_junction_count == 0
    # Interior vertex removed by ear-clipping re-triangulation: 4 triangles -> 2!
    assert evidence.conditioned_face_count == 2

    cond_pts = np.asarray(conditioned.mesh.coordinates, dtype=np.float64)
    conn = conditioned.mesh.connectivity
    assert isinstance(conn, PolygonalConnectivity)
    cond_tris = np.asarray(conn.cell_vertices[:, :3], dtype=np.int32)
    wedges, w_ev = extract_wedge_topology(
        cond_pts,
        cond_tris,
        policy=WedgeExtractionPolicy(min_dihedral_rad=1.0e-4, include_free_edges=False),
    )
    # Zero spurious interior diffraction edges on the flattened quad!
    assert wedges.edge_count == 0
    assert w_ev.coplanar_filtered_count == 1

    # 2. Closed extruded footprint preserves signed volume accurately.
    footprint = np.asarray(
        [[0.0, 0.0], [3.0, 0.0], [3.0, 2.0], [0.0, 2.0]], dtype=np.float64
    )
    building = extrude_footprint_surface(
        footprint, 0.0, 5.0, _surface_metadata("building")
    )
    cond_bldg, ev_bldg = condition_surface_for_wave_propagation(
        building, MeshConditioningPolicy(enforce_manifold_shell=True)
    )
    assert ev_bldg.successful
    assert ev_bldg.open_boundary_edge_count == 0
    assert ev_bldg.nonmanifold_edge_count == 0
    assert ev_bldg.signed_volume_error < 1.0e-12
    assert cond_bldg.audit().valid

    # 3. Open shell fails enforce_manifold_shell=True gate explicitly.
    _, ev_open_fail = condition_surface_for_wave_propagation(
        quad_surface, MeshConditioningPolicy(enforce_manifold_shell=True)
    )
    assert not ev_open_fail.successful
    assert ev_open_fail.open_boundary_edge_count == 4

    # 4. Non-manifold edge (3 triangles sharing edge (0, 1)) reported fail-closed.
    nm_pts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    nm_tris = np.asarray([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)
    _, _, ev_nm = condition_triangles_for_wave_propagation(
        nm_pts, nm_tris, MeshConditioningPolicy(enforce_manifold_shell=False)
    )
    assert not ev_nm.successful
    assert ev_nm.nonmanifold_edge_count == 1

    # 5. T-junction detected accurately (vertex 4 lies on midpoint of edge (1, 2)).
    tj_pts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    tj_tris = np.asarray([[0, 1, 2], [0, 2, 3], [1, 5, 4], [4, 5, 2]], dtype=np.int32)
    tj_surface = SurfaceModel.from_triangles(
        tj_pts, tj_tris, _surface_metadata("t-junction"), repair_orientation=True
    )
    _, ev_tj = condition_surface_for_wave_propagation(
        tj_surface, MeshConditioningPolicy(enforce_manifold_shell=False)
    )
    assert not ev_tj.successful
    assert ev_tj.t_junction_count >= 1


def test_wedge_topology_cube_screen_prisms_and_abutting_contact_suppression() -> None:
    # 1. Right-angle cube: exactly 12 convex edges with exterior wedge factor n = 3/2,
    # 6 coplanar face diagonals filtered out!
    cube_v, cube_f = _cube_arrays(half=1.0)
    w_cube, ev_cube = extract_wedge_topology(cube_v, cube_f)
    assert w_cube.edge_count == 12
    assert w_cube.edge_bvh is not None
    assert ev_cube.coplanar_filtered_count == 6
    assert ev_cube.free_edge_count == 0
    np.testing.assert_allclose(np.asarray(w_cube.exterior_wedge_factor), 1.5, atol=1e-12)
    assert not bool(jnp.any(w_cube.is_free_edge))

    # 2. Thin screen (open quad): 4 free edges with n = 2.0 and 1 coplanar diagonal filtered.
    screen_v = np.asarray(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    screen_f = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    w_screen, ev_screen = extract_wedge_topology(
        screen_v, screen_f, policy=WedgeExtractionPolicy(include_free_edges=True)
    )
    assert w_screen.edge_count == 4
    assert ev_screen.free_edge_count == 4
    assert bool(jnp.all(w_screen.is_free_edge))
    np.testing.assert_allclose(
        np.asarray(w_screen.exterior_wedge_factor), 2.0, atol=1e-12
    )

    # 3. Acute (60 deg -> n = 5/3) and obtuse (120 deg -> n = 4/3) triangular prisms.
    for alpha, expected_n in (
        (math.pi / 3.0, 5.0 / 3.0),
        (2.0 * math.pi / 3.0, 4.0 / 3.0),
    ):
        pv, pf = _prism_arrays(alpha)
        w_prism, _ = extract_wedge_topology(pv, pf)
        # Find the vertical edge along (0, 0, 0) -> (0, 0, 2).
        starts = np.asarray(w_prism.edge_start)
        ends = np.asarray(w_prism.edge_end)
        mid_xy = np.hypot(
            0.5 * (starts[:, 0] + ends[:, 0]), 0.5 * (starts[:, 1] + ends[:, 1])
        )
        front_edge = int(np.argmin(mid_xy))
        np.testing.assert_allclose(
            float(w_prism.exterior_wedge_factor[front_edge]), expected_n, atol=1e-12
        )

    # 4. Abutting buildings along x = 1.0: shared seam edges suppressed by contact_tolerance_m.
    va, fa = _cube_arrays(center=(0.5, 0.0, 0.0), half=0.5)
    vb, fb = _cube_arrays(center=(1.5, 0.0, 0.0), half=0.5)
    both_v = np.vstack((va, vb))
    both_f = np.vstack((fa, fb + va.shape[0]))
    obj_ids = np.concatenate(
        (
            np.zeros((fa.shape[0],), dtype=np.int32),
            np.ones((fb.shape[0],), dtype=np.int32),
        )
    )
    w_unsupp, _ = extract_wedge_topology(
        both_v,
        both_f,
        policy=WedgeExtractionPolicy(contact_tolerance_m=0.0),
        face_object_ids=obj_ids,
    )
    w_supp, ev_supp = extract_wedge_topology(
        both_v,
        both_f,
        policy=WedgeExtractionPolicy(contact_tolerance_m=1.0e-3),
        face_object_ids=obj_ids,
    )
    assert w_unsupp.edge_count == 24
    # All 8 seam edges on the abutting wall x = 1.0 are suppressed -> 16 exterior edges remain.
    assert ev_supp.contact_suppressed_count == 8
    assert w_supp.edge_count == 16

    # 5. Object diffraction mask disables diffraction on object 1.
    w_masked, ev_masked = extract_wedge_topology(
        both_v,
        both_f,
        policy=WedgeExtractionPolicy(
            contact_tolerance_m=0.0, object_diffraction_mask=(True, False)
        ),
        face_object_ids=obj_ids,
    )
    assert w_masked.edge_count == 12
    assert ev_masked.masked_object_skipped_count == 18


@pytest.mark.strict_jax
def test_spatial_surface_hash_roundtrip_poles_antimeridian_and_coarsening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert RESERVED_CLASS_PREFIX_BITS == 19
    cfg = SpatialSurfaceHashConfig()

    # Round-trip across equator, mid-latitudes, north/south poles, and antimeridian ±pi.
    lats = jnp.asarray(
        [0.0, 0.65, -0.82, 0.5 * math.pi, -0.5 * math.pi, 0.3, 0.3], dtype=jnp.float64
    )
    lons = jnp.asarray(
        [0.0, 1.23, -2.41, 0.4, -1.7, math.pi, -math.pi], dtype=jnp.float64
    )
    keys = encode_octahedral_morton_hash(lats, lons, config=cfg)
    assert keys.dtype == jnp.uint64
    assert not bool(jnp.any(is_reserved_surface_hash(keys, config=cfg)))

    # Antimeridian continuity: +pi and -pi at identical latitude yield the exact same hash!
    assert int(keys[5]) == int(keys[6])

    dec_lat, dec_lon = decode_octahedral_morton_hash(keys, config=cfg)
    # Check 3D unit-vector angular error (< 2e-6 rad everywhere, including poles!).
    x_true = jnp.cos(lats) * jnp.cos(lons)
    y_true = jnp.cos(lats) * jnp.sin(lons)
    z_true = jnp.sin(lats)
    x_dec = jnp.cos(dec_lat) * jnp.cos(dec_lon)
    y_dec = jnp.cos(dec_lat) * jnp.sin(dec_lon)
    z_dec = jnp.sin(dec_lat)
    cos_err = jnp.clip(x_true * x_dec + y_true * y_dec + z_true * z_dec, -1.0, 1.0)
    ang_err = jnp.arccos(cos_err)
    assert float(jnp.max(ang_err)) < 2.0e-6

    # Reserved classes never collide with spatial keys and stay invariant under coarsening.
    reserved_keys = jnp.stack(
        [
            encode_surface_class_hash(SurfaceHashClass.TERRAIN, config=cfg),
            encode_surface_class_hash(SurfaceHashClass.INTERIOR_FLOOR, config=cfg),
            encode_surface_class_hash(SurfaceHashClass.BUILDING_FOOTPRINT, config=cfg),
        ]
    )
    assert bool(jnp.all(is_reserved_surface_hash(reserved_keys, config=cfg)))
    assert len(set(int(v) for v in reserved_keys)) == 3
    for shift in (0, 4, 16, 32, cfg.morton_bits):
        coarsened_res = coarsen_surface_hash(reserved_keys, shift, config=cfg)
        np.testing.assert_array_equal(
            np.asarray(coarsened_res), np.asarray(reserved_keys)
        )
        coarsened_sp = coarsen_surface_hash(keys, shift, config=cfg)
        assert not bool(
            np.any(np.isin(np.asarray(coarsened_sp), np.asarray(reserved_keys)))
        )

    # Hierarchical coarsening monotonicity: distinct key count is non-increasing with shift.
    grid_lat = jnp.linspace(-1.2, 1.2, 32, dtype=jnp.float64)
    grid_lon = jnp.linspace(-3.0, 3.0, 32, dtype=jnp.float64)
    ll_lat, ll_lon = jnp.meshgrid(grid_lat, grid_lon, indexing="ij")
    grid_keys = encode_octahedral_morton_hash(
        ll_lat.reshape((-1,)), ll_lon.reshape((-1,)), config=cfg
    )
    prev_unique = grid_keys.size + 1
    for shift in (0, 8, 16, 24, 32, 40, cfg.morton_bits):
        coarse = coarsen_surface_hash(grid_keys, shift, config=cfg)
        n_unique = int(np.unique(np.asarray(coarse)).size)
        assert n_unique <= prev_unique
        prev_unique = n_unique
    assert prev_unique == 1

    # Fail-closed when x64 is disabled.
    monkeypatch.setattr(_surface_hash, "x64_enabled", lambda: False)
    with pytest.raises(ValueError, match="x64"):
        encode_octahedral_morton_hash(lats, lons, config=cfg)


@pytest.mark.strict_jax
def test_path_visibility_refuses_incomplete_ray_traversal() -> None:
    surface = np.asarray(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    prepared = prepare_triangle_ray_query(
        TriangleRayQueryPlan(surface, faces, leaf_size=1)
    )
    capped = prepare_triangle_ray_query(
        TriangleRayQueryPlan(surface, faces, leaf_size=1, max_traversal_steps=1)
    )
    discovery = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=0, max_paths=1, include_specular=False, include_diffraction=False
        )
    )
    start = jnp.asarray([-0.25, -0.25, 1.0], dtype=jnp.float64)
    clear_end = jnp.asarray([0.25, 0.25, 1.0], dtype=jnp.float64)
    blocked_end = jnp.asarray([-0.25, -0.25, -1.0], dtype=jnp.float64)
    candidate = discover_wave_paths(prepared, start, clear_end, discovery)
    assert int(candidate.valid_path_count) == 1
    with pytest.raises(RuntimeError, match="TRAVERSAL_CAPACITY_EXHAUSTED"):
        discover_wave_paths(capped, start, blocked_end, discovery)

    refinement = jax.jit(refine_fermat_paths)
    refused = refinement(candidate, capped, start, blocked_end, FermatStationPlan())
    assert not bool(refused.valid_mask[0])
    assert int(refused.rejection_reasons[0]) == PathRejectionReason.VISIBILITY_UNRESOLVED
    occluded = refinement(candidate, prepared, start, blocked_end, FermatStationPlan())
    assert not bool(occluded.valid_mask[0])
    assert int(occluded.rejection_reasons[0]) == PathRejectionReason.OCCLUDED


@pytest.mark.strict_jax
def test_path_discovery_mirror_cube_keller_cone_occlusion_anchors_and_overflow() -> None:
    # 1. Fibonacci directions unit norm & centroid near origin.
    dirs = fibonacci_sphere_directions(256, dtype=jnp.float64)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(dirs), axis=-1), 1.0, atol=1e-13)
    assert float(np.linalg.norm(np.mean(np.asarray(dirs), axis=0))) < 0.02

    # 2. Mirror cube room [-2, 2]^3: verify 1-, 2-, and 3-bounce specular exact lengths!
    room_v, room_f = _cube_arrays(center=(0.0, 0.0, 0.0), half=2.0)
    # Flip cube inward so normals point into the room.
    room_f_in = room_f[:, [0, 2, 1]]
    mesh = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            room_v, room_f_in, entity_ids=np.repeat(np.arange(6, dtype=np.int32), 2)
        )
    )
    tx = jnp.asarray([0.4, -0.5, 0.2], dtype=jnp.float64)
    rx = jnp.asarray([-0.6, 0.3, -0.1], dtype=jnp.float64)
    policy = PathDiscoveryPolicy(
        max_bounces=3,
        max_paths=256,
        num_rays=512,
        include_los=True,
        include_specular=True,
        include_diffraction=False,
    )
    candidates = discover_wave_paths(mesh, tx, rx, PathDiscoveryPlan(policy))
    refined = refine_fermat_paths(
        candidates, mesh, tx, rx, FermatStationPlan(derivative_mode="implicit-fermat")
    )

    valid_mask = np.asarray(refined.valid_mask)
    bounces = np.asarray(refined.bounce_counts)[valid_mask]
    lengths = np.asarray(refined.path_lengths)[valid_mask]
    residuals = np.asarray(refined.fermat_residual_norms)[valid_mask]
    assert np.all(residuals < 1.0e-11)
    assert 0 in bounces and 1 in bounces and 2 in bounces and 3 in bounces

    # Exact analytical mirror-image lengths for reflections across x=+2 (1-bounce),
    # x=+2 then y=+2 (2-bounce), and x=+2 -> y=+2 -> z=+2 (3-bounce):
    tx_np = np.asarray(tx)
    rx_np = np.asarray(rx)
    img_x = np.asarray([4.0 - tx_np[0], tx_np[1], tx_np[2]])
    img_xy = np.asarray([4.0 - tx_np[0], 4.0 - tx_np[1], tx_np[2]])
    img_xyz = np.asarray([4.0 - tx_np[0], 4.0 - tx_np[1], 4.0 - tx_np[2]])
    for b_order, expected_len in (
        (0, float(np.linalg.norm(rx_np - tx_np))),
        (1, float(np.linalg.norm(rx_np - img_x))),
        (2, float(np.linalg.norm(rx_np - img_xy))),
        (3, float(np.linalg.norm(rx_np - img_xyz))),
    ):
        b_lens = lengths[bounces == b_order]
        assert np.min(np.abs(b_lens - expected_len)) < 1.0e-10

    # 3. Overflow evidence when max_paths is smaller than total discovered paths.
    tight_policy = PathDiscoveryPolicy(
        max_bounces=2, max_paths=3, num_rays=256, include_diffraction=False
    )
    tight_cand = discover_wave_paths(mesh, tx, rx, PathDiscoveryPlan(tight_policy))
    assert bool(tight_cand.discovery_overflow)
    assert int(tight_cand.truncation_status) == 1
    assert int(tight_cand.total_discovered_count) > 3
    assert int(tight_cand.valid_path_count) == 3

    # 4. Look-anchor face-sequence stability under small target motion.
    anchor_plan = build_look_anchor_plan(
        mesh,
        np.asarray([[0.4, -0.5, 0.2]], dtype=np.float64),
        np.asarray([[-0.6, 0.3, -0.1]], dtype=np.float64),
        PathDiscoveryPolicy(
            max_bounces=2,
            max_paths=128,
            num_rays=64,
            include_diffraction=False,
            anchor_radius=1.0,
        ),
    )
    cand_a = discover_wave_paths(mesh, tx, rx, anchor_plan)
    cand_b = discover_wave_paths(
        mesh, tx, rx + jnp.asarray([0.02, -0.01, 0.015], dtype=jnp.float64), anchor_plan
    )
    hashes_a = set(
        int(h)
        for h, v in zip(cand_a.path_hashes, cand_a.valid_mask, strict=True)
        if bool(v)
    )
    hashes_b = set(
        int(h)
        for h, v in zip(cand_b.path_hashes, cand_b.valid_mask, strict=True)
        if bool(v)
    )
    # Every valid path sequence cached at the anchor remains present under small perturbation!
    assert hashes_a.issubset(hashes_b)

    # 5. Keller-cone 1st-order diffraction on a half-plane screen edge.
    screen_v = np.asarray(
        [[0.0, -3.0, 0.0], [0.0, 3.0, 0.0], [0.0, 3.0, -3.0], [0.0, -3.0, -3.0]],
        dtype=np.float64,
    )
    screen_f = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    screen_mesh = prepare_triangle_ray_query(TriangleRayQueryPlan(screen_v, screen_f))
    screen_wedges, _ = extract_wedge_topology(
        screen_v, screen_f, policy=WedgeExtractionPolicy(include_free_edges=True)
    )
    tx_d = jnp.asarray([-2.0, -1.0, -0.5], dtype=jnp.float64)
    rx_d = jnp.asarray([3.0, 2.0, -0.8], dtype=jnp.float64)
    diff_policy = PathDiscoveryPolicy(
        max_bounces=1,
        max_paths=16,
        num_rays=32,
        include_los=True,
        include_specular=False,
        include_diffraction=True,
    )
    diff_cand = discover_wave_paths(
        screen_mesh, tx_d, rx_d, PathDiscoveryPlan(diff_policy), wedges=screen_wedges
    )
    diff_ref = refine_fermat_paths(
        diff_cand,
        screen_mesh,
        tx_d,
        rx_d,
        FermatStationPlan(derivative_mode="implicit-fermat"),
        wedges=screen_wedges,
    )
    # LoS is blocked by the screen (z < 0), diffraction over top edge z = 0 succeeds!
    valid_diff = np.flatnonzero(
        np.asarray(diff_ref.valid_mask)
        & (np.asarray(diff_ref.bounce_counts) == 1)
        & (
            np.asarray(diff_ref.interaction_kinds[:, 0])
            == int(PathInteractionKind.DIFFRACTION)
        )
    )
    assert valid_diff.size >= 1
    # Check exact Keller-cone law ê_in · ê_edge == ê_out · ê_edge!
    slot = int(valid_diff[0])
    e_idx = int(diff_ref.edge_indices[slot, 0])
    e_hat = np.asarray(screen_wedges.edge_axis[e_idx])
    d_in = np.asarray(diff_ref.segment_directions[slot, 0])
    d_out = np.asarray(diff_ref.segment_directions[slot, 1])
    np.testing.assert_allclose(
        float(np.dot(d_in, e_hat)), float(np.dot(d_out, e_hat)), atol=1e-12
    )

    # 6. Occluded mirror-image path explicitly rejected with PathRejectionReason.OCCLUDED.
    # Mirror at z = 0 plus an opaque blocker screen at z = 1 directly between TX/RX and mirror.
    occ_v = np.asarray(
        [
            [-4.0, -4.0, 0.0],
            [4.0, -4.0, 0.0],
            [4.0, 4.0, 0.0],
            [-4.0, 4.0, 0.0],
            [-2.0, -2.0, 1.0],
            [2.0, -2.0, 1.0],
            [2.0, 2.0, 1.0],
            [-2.0, 2.0, 1.0],
        ],
        dtype=np.float64,
    )
    occ_f = np.asarray([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
    occ_mesh = prepare_triangle_ray_query(TriangleRayQueryPlan(occ_v, occ_f))
    forced_cand = PathCandidateTopology(
        vertices=jnp.zeros((1, 3, 3), dtype=jnp.float64),
        normals=jnp.asarray([[[0.0, 0.0, 1.0]]], dtype=jnp.float64),
        face_indices=jnp.asarray([[0]], dtype=jnp.int32),
        edge_indices=jnp.asarray([[-1]], dtype=jnp.int32),
        interaction_kinds=jnp.asarray(
            [[int(PathInteractionKind.SPECULAR)]], dtype=jnp.int32
        ),
        object_indices=jnp.asarray([[0]], dtype=jnp.int32),
        valid_mask=jnp.asarray([True], dtype=jnp.bool_),
        bounce_counts=jnp.asarray([1], dtype=jnp.int32),
        path_hashes=jnp.asarray([1], dtype=jnp.uint64),
        valid_path_count=jnp.asarray(1, dtype=jnp.int32),
        total_discovered_count=jnp.asarray(1, dtype=jnp.int32),
        discovery_overflow=jnp.asarray(False, dtype=jnp.bool_),
        truncation_status=jnp.asarray(0, dtype=jnp.int32),
        max_paths=1,
        max_bounces=1,
    )
    occ_ref = refine_fermat_paths(
        forced_cand,
        occ_mesh,
        jnp.asarray([-0.5, -0.5, 3.0], dtype=jnp.float64),
        jnp.asarray([0.5, 0.2, 3.0], dtype=jnp.float64),
        FermatStationPlan(derivative_mode="implicit-fermat"),
    )
    assert not bool(occ_ref.valid_mask[0])
    assert int(occ_ref.rejection_reasons[0]) == int(PathRejectionReason.OCCLUDED)


@pytest.mark.strict_jax
def test_implicit_fermat_jvp_and_vjp_match_finite_differences() -> None:
    # Single large planar reflector z = 0 (split into two triangles).
    base_v = jnp.asarray(
        [[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]],
        dtype=jnp.float64,
    )
    tris = jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)
    mesh = prepare_triangle_ray_query(TriangleRayQueryPlan(base_v, tris))

    # Candidate: 1-bounce specular reflection on face 0 (triangle (0, 1, 2)).
    cand = PathCandidateTopology(
        vertices=jnp.zeros((1, 3, 3), dtype=jnp.float64),
        normals=jnp.asarray([[[0.0, 0.0, 1.0]]], dtype=jnp.float64),
        face_indices=jnp.asarray([[0]], dtype=jnp.int32),
        edge_indices=jnp.asarray([[-1]], dtype=jnp.int32),
        interaction_kinds=jnp.asarray(
            [[int(PathInteractionKind.SPECULAR)]], dtype=jnp.int32
        ),
        object_indices=jnp.asarray([[0]], dtype=jnp.int32),
        valid_mask=jnp.asarray([True], dtype=jnp.bool_),
        bounce_counts=jnp.asarray([1], dtype=jnp.int32),
        path_hashes=jnp.asarray([1], dtype=jnp.uint64),
        valid_path_count=jnp.asarray(1, dtype=jnp.int32),
        total_discovered_count=jnp.asarray(1, dtype=jnp.int32),
        discovery_overflow=jnp.asarray(False, dtype=jnp.bool_),
        truncation_status=jnp.asarray(0, dtype=jnp.int32),
        max_paths=1,
        max_bounces=1,
    )
    plan_imp = FermatStationPlan(derivative_mode="implicit-fermat")
    plan_det = FermatStationPlan(derivative_mode="detached")
    plan_sm = FermatStationPlan(derivative_mode="smooth-visibility")

    tx0 = jnp.asarray([0.8, -1.2, 2.5], dtype=jnp.float64)
    rx0 = jnp.asarray([2.4, -0.4, 3.2], dtype=jnp.float64)
    # Parameterize tilted reflector: z(x, y) = z_shift + tilt_x * x + tilt_y * y.
    plane0 = jnp.asarray([0.1, 0.08, -0.05], dtype=jnp.float64)
    w_pt = jnp.asarray([1.7, -0.9, 2.3], dtype=jnp.float64)

    def make_vertices(plane: jax.Array) -> jax.Array:
        z_shift, tx_slope, ty_slope = plane[0], plane[1], plane[2]
        zs = z_shift + tx_slope * base_v[:, 0] + ty_slope * base_v[:, 1]
        return base_v.at[:, 2].set(zs)

    def objective_imp(tx: jax.Array, rx: jax.Array, plane: jax.Array) -> jax.Array:
        geom = refit_triangle_ray_geometry(
            mesh, make_vertices(plane), geometry_id="tilted"
        )
        ref = refine_fermat_paths(cand, mesh, tx, rx, plan_imp, geometry=geom)
        return jnp.sum(ref.vertices[0, 1] * w_pt) + 0.5 * ref.path_lengths[0]

    # Check VJP + JVP against central finite differences to < 1e-7!
    grads = jax.grad(objective_imp, argnums=(0, 1, 2))(tx0, rx0, plane0)
    dtx = jnp.asarray([0.2, -0.3, 0.15], dtype=jnp.float64)
    drx = jnp.asarray([-0.25, 0.1, 0.3], dtype=jnp.float64)
    dpl = jnp.asarray([0.1, -0.05, 0.07], dtype=jnp.float64)
    _, jvp_val = jax.jvp(objective_imp, (tx0, rx0, plane0), (dtx, drx, dpl))
    eps = 1.0e-6
    fd_val = (
        objective_imp(tx0 + eps * dtx, rx0 + eps * drx, plane0 + eps * dpl)
        - objective_imp(tx0 - eps * dtx, rx0 - eps * drx, plane0 - eps * dpl)
    ) / (2.0 * eps)
    vjp_dot = jnp.sum(grads[0] * dtx) + jnp.sum(grads[1] * drx) + jnp.sum(grads[2] * dpl)
    np.testing.assert_allclose(float(jvp_val), float(fd_val), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(float(vjp_dot), float(jvp_val), rtol=1e-10, atol=1e-10)

    # Check component-wise gradient wrt tilted reflector plane parameters!
    for idx in range(3):
        delta = jnp.zeros((3,), dtype=jnp.float64).at[idx].set(eps)
        fd_i = (
            objective_imp(tx0, rx0, plane0 + delta)
            - objective_imp(tx0, rx0, plane0 - delta)
        ) / (2.0 * eps)
        np.testing.assert_allclose(
            float(grads[2][idx]), float(fd_i), rtol=1e-7, atol=1e-7
        )

    # Verify detached mode produces exact zero gradients.
    def objective_det(tx: jax.Array, rx: jax.Array, plane: jax.Array) -> jax.Array:
        geom = refit_triangle_ray_geometry(
            mesh, make_vertices(plane), geometry_id="tilted"
        )
        ref = refine_fermat_paths(cand, mesh, tx, rx, plan_det, geometry=geom)
        return jnp.sum(ref.vertices[0, 1] * w_pt) + 0.5 * ref.path_lengths[0]

    det_grads = jax.grad(objective_det, argnums=(0, 1, 2))(tx0, rx0, plane0)
    for g in det_grads:
        np.testing.assert_allclose(np.asarray(g), 0.0, atol=1e-15)

    # Verify smooth-visibility mode produces finite smooth visibility weight & gradients.
    def objective_smooth(tx: jax.Array) -> jax.Array:
        geom = refit_triangle_ray_geometry(
            mesh, make_vertices(plane0), geometry_id="tilted"
        )
        ref = refine_fermat_paths(cand, mesh, tx, rx0, plan_sm, geometry=geom)
        return ref.visibility_weights[0] * ref.path_lengths[0]

    g_sm = jax.grad(objective_smooth)(tx0)
    assert bool(jnp.all(jnp.isfinite(g_sm)))

    # Also verify implicit-fermat JVP/VJP for moving Keller-cone diffraction edge!
    diff_cand = PathCandidateTopology(
        vertices=jnp.zeros((1, 3, 3), dtype=jnp.float64),
        normals=jnp.asarray([[[0.0, 0.0, 1.0]]], dtype=jnp.float64),
        face_indices=jnp.asarray([[0]], dtype=jnp.int32),
        edge_indices=jnp.asarray([[0]], dtype=jnp.int32),
        interaction_kinds=jnp.asarray(
            [[int(PathInteractionKind.DIFFRACTION)]], dtype=jnp.int32
        ),
        object_indices=jnp.asarray([[0]], dtype=jnp.int32),
        valid_mask=jnp.asarray([True], dtype=jnp.bool_),
        bounce_counts=jnp.asarray([1], dtype=jnp.int32),
        path_hashes=jnp.asarray([2], dtype=jnp.uint64),
        valid_path_count=jnp.asarray(1, dtype=jnp.int32),
        total_discovered_count=jnp.asarray(1, dtype=jnp.int32),
        discovery_overflow=jnp.asarray(False, dtype=jnp.bool_),
        truncation_status=jnp.asarray(0, dtype=jnp.int32),
        max_paths=1,
        max_bounces=1,
    )
    e0_start = jnp.asarray([[0.0, -3.0, 1.5]], dtype=jnp.float64)
    e0_end = jnp.asarray([[0.2, 3.0, 1.8]], dtype=jnp.float64)
    tx_e = jnp.asarray([-2.0, -0.8, 2.4], dtype=jnp.float64)
    rx_e = jnp.asarray([2.5, 1.1, 2.2], dtype=jnp.float64)

    def objective_diff(es: jax.Array, ee: jax.Array) -> jax.Array:
        ref = refine_fermat_paths(
            diff_cand, mesh, tx_e, rx_e, plan_imp, edge_start=es, edge_end=ee
        )
        return jnp.sum(ref.vertices[0, 1] * w_pt) + ref.path_lengths[0]

    g_es, g_ee = jax.grad(objective_diff, argnums=(0, 1))(e0_start, e0_end)
    des = jnp.asarray([[0.1, 0.0, -0.2]], dtype=jnp.float64)
    dee = jnp.asarray([[-0.05, 0.0, 0.15]], dtype=jnp.float64)
    _, jvp_d = jax.jvp(objective_diff, (e0_start, e0_end), (des, dee))
    fd_d = (
        objective_diff(e0_start + eps * des, e0_end + eps * dee)
        - objective_diff(e0_start - eps * des, e0_end - eps * dee)
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_d), float(fd_d), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(
        float(jnp.sum(g_es * des) + jnp.sum(g_ee * dee)),
        float(jvp_d),
        rtol=1e-10,
        atol=1e-10,
    )


def test_los_only_zero_max_bounces() -> None:
    """Line-of-sight discovery and refinement work cleanly when max_bounces == 0."""
    v = np.asarray(
        [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    f = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = prepare_triangle_ray_query(TriangleRayQueryPlan(v, f))
    tx = jnp.asarray([-1.0, 0.0, 1.5], dtype=jnp.float64)
    rx = jnp.asarray([2.0, 0.0, 1.5], dtype=jnp.float64)
    policy = PathDiscoveryPolicy(
        max_bounces=0,
        max_paths=4,
        num_rays=8,
        include_los=True,
        include_specular=False,
        include_diffraction=False,
    )
    candidates = discover_wave_paths(mesh, tx, rx, PathDiscoveryPlan(policy))
    assert int(candidates.valid_path_count) == 1
    for mode in ("detached", "implicit-fermat", "smooth-visibility"):
        refined = refine_fermat_paths(
            candidates,
            mesh,
            tx,
            rx,
            FermatStationPlan(derivative_mode=mode),
        )
        assert bool(refined.valid_mask[0])
        np.testing.assert_allclose(float(refined.path_lengths[0]), 3.0, atol=1e-12)
