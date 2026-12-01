#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._admissibility import AdmissibilityReason
from phydrax.discretization.spatial._morton import (
    decode_ordered_float32,
    encode_ordered_aabb_bounds,
    encode_ordered_float32,
    morton_encode_integer,
    pack_env_morton_keys,
    pack_env_ordered_bounds,
)
from phydrax.discretization.spatial._sdf_subgrid import (
    _repair_holes_eikonal,
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
    sample_quantized_subgrid_sdf,
    SDFHoleRepairPolicy,
    SDFSubgridQuantization,
    SDFSubgridReason,
)
from phydrax.geometry import Box, Sphere, Torus
from phydrax.geometry.simplicial import TriangleBVH, TriangleMesh


pytestmark = pytest.mark.strict_jax


def _icosphere_mesh(
    subdivisions: int = 2, radius: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented triangulated sphere mesh."""
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    verts = np.asarray(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=-1, keepdims=True)
    faces = np.asarray(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )
    for _ in range(subdivisions):
        edge_mid: dict[tuple[int, int], int] = {}
        vert_list = [v for v in verts]
        new_faces: list[list[int]] = []

        def midpoint(i: int, j: int) -> int:
            key = (min(i, j), max(i, j))
            if key in edge_mid:
                return edge_mid[key]
            m = vert_list[i] + vert_list[j]
            m = m / np.linalg.norm(m)
            idx = len(vert_list)
            vert_list.append(m)
            edge_mid[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend(
                [
                    [int(a), ab, ca],
                    [int(b), bc, ab],
                    [int(c), ca, bc],
                    [ab, bc, ca],
                ]
            )
        verts = np.asarray(vert_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)
    return verts * radius, faces


@pytest.mark.parametrize(
    ("shape_name", "geometry", "tol_map"),
    [
        pytest.param(
            "sphere",
            Sphere((0.0, 0.0, 0.0), 0.75).compile(),
            {"uint8": 1.5e-2, "uint16": 4.0e-3, "float32": 4.0e-3},
            id="sphere",
        ),
        pytest.param(
            "box",
            Box((0.0, 0.0, 0.0), (1.2, 1.0, 0.8)).compile(),
            {"uint8": 2.0e-2, "uint16": 1.5e-2, "float32": 1.5e-2},
            id="box",
        ),
        pytest.param(
            "torus",
            Torus((0.0, 0.0, 0.0), 0.35, 0.85).compile(),
            {"uint8": 2.0e-2, "uint16": 6.0e-3, "float32": 6.0e-3},
            id="torus",
        ),
    ],
)
def test_quantized_subgrid_sdf_accuracy_across_quantizations(
    shape_name: str,
    geometry: phx.geometry.CompiledGeometry,
    tol_map: dict[str, float],
) -> None:
    del shape_name
    rng = np.random.default_rng(42)
    low = np.asarray(geometry.bounds[0], dtype=np.float64)
    high = np.asarray(geometry.bounds[1], dtype=np.float64)
    query_pts = jnp.asarray(
        rng.uniform(low - 0.05, high + 0.05, size=(256, 3)), dtype=jnp.float64
    )
    exact_dist = np.asarray(
        jax.vmap(geometry.signed_distance)(query_pts), dtype=np.float64
    )
    near_mask = np.abs(exact_dist) <= 0.12

    sdfs = {}
    errors: dict[str, float] = {}
    for quant in ("uint8", "uint16", "float32"):
        q_mode: SDFSubgridQuantization = quant
        plan = QuantizedSubgridSDFPlan(
            coarse_dims=(8, 8, 8),
            subgrid_size=4,
            quantization=q_mode,
            narrow_band_relative=0.04,
            linearity_tolerance=1.0e-5,
            bounds_padding_relative=0.15,
        )
        sdf = build_quantized_subgrid_sdf(geometry, plan)
        phx.typing.validate(sdf)
        sdfs[quant] = sdf
        assert sdf.evidence.finite
        assert sdf.evidence.active_blocks > 0
        assert sdf.evidence.compression_ratio > 1.0

        res = eqx.filter_jit(sample_quantized_subgrid_sdf)(sdf, query_pts)
        phx.typing.validate(res)
        assert bool(jnp.all(res.in_bounds))
        assert bool(res.admissibility.globally_eligible)
        dist = np.asarray(res.distance, dtype=np.float64)
        max_near_err = float(np.max(np.abs(dist[near_mask] - exact_dist[near_mask])))
        errors[quant] = max_near_err
        assert max_near_err < tol_map[quant]

    # Strict quantization bound between uint8/uint16 and float32 on subgrid cells.
    res_f32 = sample_quantized_subgrid_sdf(sdfs["float32"], query_pts)
    for quant in ("uint8", "uint16"):
        res_q = sample_quantized_subgrid_sdf(sdfs[quant], query_pts)
        on_subgrid = np.asarray(res_q.used_subgrid, dtype=np.bool_)
        assert np.any(on_subgrid)
        diff = np.abs(
            np.asarray(res_q.distance, dtype=np.float64)[on_subgrid]
            - np.asarray(res_f32.distance, dtype=np.float64)[on_subgrid]
        )
        bound = float(res_q.quantization_error_bound)
        assert bound > 0.0
        assert float(np.max(diff)) <= bound + 1.0e-5
    assert 0.0 <= float(sdfs["float32"].quantization_error_bound) < 1.0e-5
    assert (
        sdfs["uint8"].quantization_error_bound
        > sdfs["uint16"].quantization_error_bound
        > sdfs["float32"].quantization_error_bound
    )
    assert errors["uint16"] <= errors["uint8"] + 1.0e-5


def test_planar_region_linearity_pruning_on_box() -> None:
    box = Box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(8, 8, 8),
        subgrid_size=4,
        quantization="float32",
        narrow_band_relative=0.05,
        linearity_tolerance=1.0e-4,
        lower_bound=(-1.4, -1.4, -1.4),
        upper_bound=(1.4, 1.4, 1.4),
    )
    sdf = build_quantized_subgrid_sdf(box, plan)
    assert sdf.evidence.enclosure_certified
    assert sdf.evidence.pruned_outside_band_blocks > 0
    assert sdf.evidence.pruned_linear_blocks > 0
    assert sdf.evidence.active_blocks > 0
    diag = float(
        np.linalg.norm(np.asarray(sdf.upper_bound) - np.asarray(sdf.lower_bound))
    )
    assert (
        sdf.evidence.max_linearity_pruning_error
        <= plan.linearity_tolerance * diag + 1.0e-7
    )

    # Face-interior points near x = 1.0, y = z = 0.0 lie in planar regions where
    # coarse trilinear interpolation is exact and subgrids are pruned.
    planar_pts = jnp.asarray(
        [[1.02, 0.05, -0.05], [0.98, -0.05, 0.05], [-1.03, 0.02, 0.02]],
        dtype=jnp.float64,
    )
    res = sample_quantized_subgrid_sdf(sdf, planar_pts)
    exact = box.signed_distance(planar_pts)
    np.testing.assert_allclose(res.distance, exact, atol=2.0e-4)
    assert not bool(jnp.all(res.used_subgrid))


def test_seamless_subgrid_and_coarse_boundary_continuity() -> None:
    sphere = Sphere((0.0, 0.0, 0.0), 0.75).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.12,
        linearity_tolerance=1.0e-5,
        lower_bound=(-1.2, -1.2, -1.2),
        upper_bound=(1.2, 1.2, 1.2),
    )
    sdf = build_quantized_subgrid_sdf(sphere, plan)
    indir = np.asarray(sdf.indirection_table)
    lower = np.asarray(sdf.lower_bound, dtype=np.float64)
    coarse_dx = np.asarray(sdf.coarse_spacing, dtype=np.float64)

    # Locate an interior subgrid/subgrid seam along X.
    sg_pairs = np.argwhere((indir[:-1, :, :] >= 0) & (indir[1:, :, :] >= 0))
    assert sg_pairs.shape[0] > 0
    ix, iy, iz = (int(v) for v in sg_pairs[0])
    x_seam = lower[0] + (ix + 1) * coarse_dx[0]
    y_mid = lower[1] + (iy + 0.37) * coarse_dx[1]
    z_mid = lower[2] + (iz + 0.63) * coarse_dx[2]
    eps = 1.0e-6
    pts_sg = jnp.asarray(
        [[x_seam - eps, y_mid, z_mid], [x_seam + eps, y_mid, z_mid]],
        dtype=jnp.float64,
    )
    res_sg = sample_quantized_subgrid_sdf(sdf, pts_sg)
    assert bool(jnp.all(res_sg.used_subgrid))
    # Duplicated boundary nodes guarantee exact C0 continuity across subgrid seams.
    assert abs(float(res_sg.distance[1] - res_sg.distance[0])) < 5.0e-6

    # Locate a coarse/subgrid seam along X.
    cs_pairs = np.argwhere((indir[:-1, :, :] >= 0) & (indir[1:, :, :] == -1))
    assert cs_pairs.shape[0] > 0
    cx, cy, cz = (int(v) for v in cs_pairs[0])
    x_c_seam = lower[0] + (cx + 1) * coarse_dx[0]
    # Exact match (up to quantization bound) at a shared coarse corner on the seam.
    y_corner = lower[1] + (cy + 1) * coarse_dx[1]
    z_corner = lower[2] + (cz + 1) * coarse_dx[2]
    pts_corner = jnp.asarray(
        [
            [x_c_seam - eps, y_corner - eps, z_corner - eps],
            [x_c_seam + eps, y_corner - eps, z_corner - eps],
        ],
        dtype=jnp.float64,
    )
    res_corner = sample_quantized_subgrid_sdf(sdf, pts_corner)
    assert bool(res_corner.used_subgrid[0]) and not bool(res_corner.used_subgrid[1])
    assert (
        abs(float(res_corner.distance[1] - res_corner.distance[0]))
        <= sdf.quantization_error_bound + 5.0e-5
    )


def test_analytical_gradient_matches_jax_grad_in_coarse_and_subgrid_cells() -> None:
    sphere = Sphere((0.0, 0.0, 0.0), 0.7).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.1,
        linearity_tolerance=1.0e-5,
        lower_bound=(-1.2, -1.2, -1.2),
        upper_bound=(1.2, 1.2, 1.2),
    )
    sdf = build_quantized_subgrid_sdf(sphere, plan)

    # Interior points strictly away from grid faces covering both coarse and subgrid cells,
    # including a point right near the zero isosurface.
    pts = jnp.asarray(
        [
            [0.7001, 0.031, -0.027],
            [0.413, 0.417, 0.419],
            [-0.517, 0.371, -0.329],
            [1.073, 1.061, 1.057],
            [-1.081, -1.043, 1.029],
            [0.053, 0.041, -0.067],
        ],
        dtype=jnp.float64,
    )
    res = sample_quantized_subgrid_sdf(sdf, pts)
    assert bool(jnp.any(res.used_subgrid))
    assert bool(jnp.any(~res.used_subgrid))

    ad_grad = jax.vmap(jax.grad(lambda p: sample_quantized_subgrid_sdf(sdf, p).distance))(
        pts
    )
    np.testing.assert_allclose(res.gradient, ad_grad, rtol=1.0e-12, atol=1.0e-12)
    norms = jnp.linalg.norm(res.normal, axis=-1)
    np.testing.assert_allclose(norms, jnp.ones_like(norms), rtol=1.0e-12, atol=1.0e-12)


def test_smooth_gradient_blended_outside_box_extrapolation() -> None:
    sphere = Sphere((0.0, 0.0, 0.0), 0.6).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="float32",
        narrow_band_relative=0.12,
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
    )
    sdf = build_quantized_subgrid_sdf(sphere, plan)

    # Face, edge, and corner outside-box probes.
    outside_pts = jnp.asarray(
        [
            [1.0001, 0.15, -0.10],
            [1.50, 0.15, -0.10],
            [2.50, 0.15, -0.10],
            [1.80, 1.40, 0.0],
            [-1.70, 1.60, -1.50],
        ],
        dtype=jnp.float64,
    )
    res = sample_quantized_subgrid_sdf(sdf, outside_pts)
    assert not bool(jnp.any(res.in_bounds))
    assert not bool(jnp.any(res.admissibility.eligible))
    assert bool(jnp.all(res.admissibility.margin < 0.0))
    outside_bit = int(SDFSubgridReason.OUTSIDE_GRID_BOX)
    assert bool(jnp.all((res.admissibility.reason_bits & outside_bit) != 0))

    # Monotone distance growth away from the box and conservative lower bound (<= exact).
    assert float(res.distance[0]) < float(res.distance[1]) < float(res.distance[2])
    exact = sphere.signed_distance(outside_pts)
    assert bool(jnp.all(res.distance <= exact + 2.0e-2))
    assert bool(jnp.all(res.distance > 0.0))

    # Continuity across the box face x = 1.0.
    face_pts = jnp.asarray(
        [[1.0 - 1.0e-6, 0.15, -0.10], [1.0 + 1.0e-6, 0.15, -0.10]],
        dtype=jnp.float64,
    )
    face_res = sample_quantized_subgrid_sdf(sdf, face_pts)
    assert abs(float(face_res.distance[1] - face_res.distance[0])) < 1.0e-5

    # Exact analytical gradient matches jax.grad outside the box and is 1-Lipschitz.
    extrap_grad = jax.vmap(
        jax.grad(lambda p: sample_quantized_subgrid_sdf(sdf, p).distance)
    )(outside_pts)
    assert bool(jnp.all(jnp.isfinite(extrap_grad)))
    np.testing.assert_allclose(res.gradient, extrap_grad, rtol=1.0e-12, atol=1.0e-12)
    grad_norms = np.linalg.norm(np.asarray(res.gradient, dtype=np.float64), axis=-1)
    assert float(np.max(grad_norms)) <= 1.0 + 1.0e-6


def test_outside_box_extrapolation_cropped_solid_continuous_and_lipschitz() -> None:
    # Reproducer 1 (d_in < 0): cropped sphere centered at (4, 0, 0), radius 6 on [-1, 1]^3.
    cropped = Sphere((4.0, 0.0, 0.0), 6.0).compile()
    plan_cropped = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=2,
        quantization="float32",
        narrow_band_relative=0.1,
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
    )
    sdf_cropped = build_quantized_subgrid_sdf(cropped, plan_cropped)

    xs = jnp.asarray([1.0 + 1.0e-6, 3.95, 3.99, 4.00, 4.01, 4.05], dtype=jnp.float64)
    line_pts = jnp.stack((xs, jnp.zeros_like(xs), jnp.zeros_like(xs)), axis=-1)
    res_crop = sample_quantized_subgrid_sdf(sdf_cropped, line_pts)
    # Zero discontinuity across x = 3.95..4.05 (formerly jumped +5.94 m).
    step_diffs = np.abs(np.diff(np.asarray(res_crop.distance[1:], dtype=np.float64)))
    assert float(np.max(step_diffs)) < 0.06
    # Continuous across box boundary x = 1.0 even when d_in < 0.
    face_pair = jnp.asarray(
        [[1.0 - 1.0e-6, 0.0, 0.0], [1.0 + 1.0e-6, 0.0, 0.0]], dtype=jnp.float64
    )
    face_crop = sample_quantized_subgrid_sdf(sdf_cropped, face_pair)
    assert abs(float(face_crop.distance[1] - face_crop.distance[0])) < 1.0e-5
    # Exact jax.grad consistency for both on-axis and off-axis d_in < 0 probes.
    probe_crop = jnp.asarray(
        [[3.95, 0.0, 0.0], [4.05, 0.0, 0.0], [2.5, 0.35, -0.25]], dtype=jnp.float64
    )
    res_p = sample_quantized_subgrid_sdf(sdf_cropped, probe_crop)
    ad_p = jax.vmap(
        jax.grad(lambda p: sample_quantized_subgrid_sdf(sdf_cropped, p).distance)
    )(probe_crop)
    np.testing.assert_allclose(res_p.gradient, ad_p, rtol=1.0e-12, atol=1.0e-12)

    # Reproducer 2 (d_in >= 0): sphere (0,0,0), r=1 on [-2, 2]^3 at off-axis (3.5, 1.5, 0).
    enclosed = Sphere((0.0, 0.0, 0.0), 1.0).compile()
    plan_enc = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=2,
        quantization="float32",
        narrow_band_relative=0.1,
        lower_bound=(-2.0, -2.0, -2.0),
        upper_bound=(2.0, 2.0, 2.0),
    )
    sdf_enc = build_quantized_subgrid_sdf(enclosed, plan_enc)
    enc_pts = jnp.asarray(
        [[3.5, 1.5, 0.0], [2.8, -1.7, 0.9], [3.0, 3.0, 3.0]], dtype=jnp.float64
    )
    res_enc = sample_quantized_subgrid_sdf(sdf_enc, enc_pts)
    ad_enc = jax.vmap(
        jax.grad(lambda p: sample_quantized_subgrid_sdf(sdf_enc, p).distance)
    )(enc_pts)
    np.testing.assert_allclose(res_enc.gradient, ad_enc, rtol=1.0e-12, atol=1.0e-12)
    # Strictly 1-Lipschitz and conservative lower bound on true distance.
    norms_enc = np.linalg.norm(np.asarray(res_enc.gradient, dtype=np.float64), axis=-1)
    assert float(np.max(norms_enc)) <= 1.0 + 1.0e-6
    exact_enc = np.asarray(enclosed.signed_distance(enc_pts), dtype=np.float64)
    assert bool(
        np.all(np.asarray(res_enc.distance, dtype=np.float64) <= exact_enc + 1.0e-2)
    )


def test_quantization_error_bound_sdf_id_lattice_alignment_and_zero_hole_repair() -> None:
    # 1. Honest quantization_error_bound across float32, uint16, uint8 & lattice alignment
    #    on non-dyadic float32 bounds (-1.1, 1.1).
    sphere = Sphere((0.0, 0.0, 0.0), 0.7).compile()
    for quant in ("float32", "uint16", "uint8"):
        q_mode: SDFSubgridQuantization = quant
        plan = QuantizedSubgridSDFPlan(
            coarse_dims=(4, 4, 4),
            subgrid_size=2,
            quantization=q_mode,
            narrow_band_relative=0.25,
            linearity_tolerance=0.0,
            lower_bound=(-1.1, -1.1, -1.1),
            upper_bound=(1.1, 1.1, 1.1),
        )
        sdf = build_quantized_subgrid_sdf(sphere, plan)
        lo = np.asarray(sdf.lower_bound, dtype=np.float64)
        hi = np.asarray(sdf.upper_bound, dtype=np.float64)
        assert bool(np.all(lo <= -1.1)) and bool(np.all(hi >= 1.1))
        nx, ny, nz = (d + 1 for d in sdf.fine_dims)
        xs = np.linspace(lo[0], hi[0], nx, dtype=np.float64)
        ys = np.linspace(lo[1], hi[1], ny, dtype=np.float64)
        zs = np.linspace(lo[2], hi[2], nz, dtype=np.float64)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        lattice_pts = jnp.asarray(
            np.stack((gx, gy, gz), axis=-1).reshape((-1, 3)), dtype=jnp.float32
        )
        exact64 = np.asarray(
            jax.vmap(sphere.signed_distance)(lattice_pts.astype(jnp.float64)),
            dtype=np.float64,
        )
        sampled32 = np.asarray(
            sample_quantized_subgrid_sdf(sdf, lattice_pts).distance, dtype=np.float64
        )
        # On active subgrid nodes, actual float32 sampling error <= quantization_error_bound.
        used_sg = np.asarray(
            sample_quantized_subgrid_sdf(sdf, lattice_pts).used_subgrid, dtype=np.bool_
        )
        assert np.any(used_sg)
        max_err = float(np.max(np.abs(sampled32[used_sg] - exact64[used_sg])))
        assert max_err <= sdf.quantization_error_bound + 1.0e-6
        assert sdf.quantization_error_bound > 0.0

    # 2. sdf_id reflects array payloads (coarse_sdf & subgrid_atlas).
    plan_id = QuantizedSubgridSDFPlan(
        coarse_dims=(4, 4, 4),
        subgrid_size=2,
        quantization="float32",
        lower_bound=(-1.0, -1.0, -1.0),
        upper_bound=(1.0, 1.0, 1.0),
    )
    sdf_a = build_quantized_subgrid_sdf(sphere, plan_id)
    perturbed_coarse = np.asarray(sdf_a.coarse_sdf).copy()
    perturbed_coarse[0, 0, 0] += np.float32(0.1)
    sdf_b = PreparedQuantizedSubgridSDF(
        coarse_sdf=perturbed_coarse,
        indirection_table=sdf_a.indirection_table,
        subgrid_atlas=sdf_a.subgrid_atlas,
        lower_bound=sdf_a.lower_bound,
        upper_bound=sdf_a.upper_bound,
        subgrid_min_value=sdf_a.subgrid_min_value,
        subgrid_scale=sdf_a.subgrid_scale,
        quantization=sdf_a.quantization,
        coarse_dims=sdf_a.coarse_dims,
        subgrid_size=sdf_a.subgrid_size,
        quantization_error_bound=sdf_a.quantization_error_bound,
        plan=sdf_a.plan,
        evidence=sdf_a.evidence,
        enclosure=sdf_a.enclosure,
    )
    assert sdf_a.sdf_id != sdf_b.sdf_id

    # 3. _repair_holes_eikonal propagates from exact phi == 0.0 surface boundary nodes
    #    even when no opposite-sign neighbor exists to trigger Phase 1.
    spacing = np.asarray((0.25, 0.25, 0.25), dtype=np.float64)
    repair_policy = SDFHoleRepairPolicy(mode="eikonal-relaxation", max_iterations=16)
    phi_pos = np.full((5, 5, 5), 10.0, dtype=np.float64)
    phi_pos[2, 2, 2] = 0.0
    rep_pos, count_pos = _repair_holes_eikonal(phi_pos, spacing, repair_policy)
    assert count_pos > 0
    assert rep_pos[2, 2, 2] == 0.0
    np.testing.assert_allclose(rep_pos[3, 2, 2], 0.25, atol=1.0e-12)
    np.testing.assert_allclose(rep_pos[4, 2, 2], 0.50, atol=1.0e-12)

    phi_neg = np.full((5, 5, 5), -10.0, dtype=np.float64)
    phi_neg[2, 2, 2] = 0.0
    rep_neg, count_neg = _repair_holes_eikonal(phi_neg, spacing, repair_policy)
    assert count_neg > 0
    assert rep_neg[2, 2, 2] == 0.0
    np.testing.assert_allclose(rep_neg[1, 2, 2], -0.25, atol=1.0e-12)
    np.testing.assert_allclose(rep_neg[0, 2, 2], -0.50, atol=1.0e-12)


def test_open_hole_mesh_eikonal_repair_reduces_defect() -> None:
    verts, faces = _icosphere_mesh(subdivisions=2, radius=0.8)
    # Remove all faces whose centroids lie in the +z polar cap (z > 0.55) to create a large hole.
    centroids = np.mean(verts[faces], axis=1)
    open_faces = faces[centroids[:, 2] <= 0.55]
    assert open_faces.shape[0] < faces.shape[0]

    bvh = TriangleBVH(TriangleMesh(verts, open_faces))
    plan_unrepaired = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="float32",
        narrow_band_relative=0.15,
        lower_bound=(-1.1, -1.1, -1.1),
        upper_bound=(1.1, 1.1, 1.1),
        sign_mode="winding_number",
        hole_repair=SDFHoleRepairPolicy(mode="none"),
    )
    plan_repaired = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="float32",
        narrow_band_relative=0.15,
        lower_bound=(-1.1, -1.1, -1.1),
        upper_bound=(1.1, 1.1, 1.1),
        sign_mode="winding_number",
        hole_repair=SDFHoleRepairPolicy(
            mode="eikonal-relaxation", max_iterations=64, eikonal_tolerance=1.0e-2
        ),
    )
    # Upstream TriangleBVH._solid_angles currently broadcasts (8, 3) - (3,) on host build;
    # keep strict dtype promotion during host build and full strict_jax on runtime queries.
    with phx.config.context(
        phx.config.NumericsConfig(dtype_promotion="strict", rank_promotion="allow")
    ):
        sdf_raw = build_quantized_subgrid_sdf(bvh, plan_unrepaired)
        sdf_fix = build_quantized_subgrid_sdf(bvh, plan_repaired)

    assert sdf_raw.evidence.repaired_hole_voxels == 0
    assert sdf_fix.evidence.repaired_hole_voxels > 0
    assert sdf_fix.evidence.max_eikonal_defect < sdf_raw.evidence.max_eikonal_defect

    # Across the repaired +z cap, |phi| should be substantially closer to the virtual sphere surface.
    cap_probe = jnp.asarray([[0.0, 0.0, 0.72], [0.0, 0.0, 0.88]], dtype=jnp.float64)
    raw_vals = np.asarray(sample_quantized_subgrid_sdf(sdf_raw, cap_probe).distance)
    fix_vals = np.asarray(sample_quantized_subgrid_sdf(sdf_fix, cap_probe).distance)
    assert np.max(np.abs(fix_vals)) < np.max(np.abs(raw_vals))

    # On a clean closed analytic sphere, Eikonal repair touches zero voxels.
    closed_sphere = Sphere((0.0, 0.0, 0.0), 0.75).compile()
    sdf_clean = build_quantized_subgrid_sdf(closed_sphere, plan_repaired)
    assert sdf_clean.evidence.repaired_hole_voxels == 0


def test_nonfinite_query_reports_admissibility_failure() -> None:
    sphere = Sphere((0.0, 0.0, 0.0), 0.7).compile()
    sdf = build_quantized_subgrid_sdf(
        sphere, QuantizedSubgridSDFPlan(coarse_dims=(4, 4, 4), subgrid_size=2)
    )
    pts = jnp.asarray([[0.2, 0.0, 0.0], [jnp.nan, 0.0, 0.0]], dtype=jnp.float64)
    res = sample_quantized_subgrid_sdf(sdf, pts)
    assert bool(res.admissibility.eligible[0])
    assert not bool(res.admissibility.eligible[1])
    assert bool(
        (res.admissibility.reason_bits[1] & int(AdmissibilityReason.NONFINITE)) != 0
    )


def test_ordered_float32_and_aabb_hysteresis_encoding() -> None:
    subnormal = np.float32(np.nextafter(np.float32(0.0), np.float32(1.0)))
    ordered_values = np.asarray(
        [
            -np.inf,
            -np.finfo(np.float32).max,
            -100.0,
            -1.0,
            -1.0e-20,
            -subnormal,
            np.float32(0.0),
            subnormal,
            1.0e-20,
            1.0,
            100.0,
            np.finfo(np.float32).max,
            np.inf,
        ],
        dtype=np.float32,
    )
    encoded = np.asarray(encode_ordered_float32(ordered_values))
    assert encoded.dtype == np.uint32
    assert np.all(encoded[:-1] < encoded[1:])

    # -0.0 and +0.0 canonicalize to the exact same ordered uint32 key.
    neg_zero = encode_ordered_float32(jnp.asarray(-0.0, dtype=jnp.float32))
    pos_zero = encode_ordered_float32(jnp.asarray(0.0, dtype=jnp.float32))
    assert int(neg_zero) == int(pos_zero)

    # Lossless round-trip across finite, subnormal, and infinite values.
    decoded = np.asarray(decode_ordered_float32(encoded))
    np.testing.assert_array_equal(decoded, ordered_values)

    # Even-min / odd-max conservative AABB encoding + grid-snap hysteresis.
    lower = jnp.asarray([[-2.5, -0.1, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float32)
    upper = jnp.asarray([[-1.0, 0.25, 0.0], [1.0, 2.0, 3.0]], dtype=jnp.float32)
    enc_lo, enc_hi = encode_ordered_aabb_bounds(lower, upper, snap_bits=4)
    assert bool(jnp.all((enc_lo & jnp.uint32(1)) == jnp.uint32(0)))
    assert bool(jnp.all((enc_hi & jnp.uint32(1)) == jnp.uint32(1)))
    assert bool(jnp.all(enc_lo < enc_hi))
    dec_lo = decode_ordered_float32(enc_lo)
    dec_hi = decode_ordered_float32(enc_hi)
    assert bool(jnp.all(dec_lo <= lower))
    assert bool(jnp.all(dec_hi >= upper))

    # 1-ULP perturbation inside the same snap bucket produces identical keys.
    base_val = jnp.asarray([1.25], dtype=jnp.float32)
    base_u32 = encode_ordered_float32(base_val)
    aligned = decode_ordered_float32(base_u32 & (~jnp.uint32(0xF)))
    jittered = decode_ordered_float32((base_u32 & (~jnp.uint32(0xF))) + jnp.uint32(3))
    lo_a, hi_a = encode_ordered_aabb_bounds(
        aligned, aligned + jnp.float32(1.0), snap_bits=4
    )
    lo_b, hi_b = encode_ordered_aabb_bounds(
        jittered, aligned + jnp.float32(1.0), snap_bits=4
    )
    np.testing.assert_array_equal(lo_a, lo_b)
    np.testing.assert_array_equal(hi_a, hi_b)


def test_multi_env_morton_keys_and_ordered_bounds_isolation() -> None:
    coords = jnp.asarray(
        [[7, 5, 3], [0, 0, 0], [6, 4, 2], [1, 2, 3], [7, 7, 7], [2, 1, 0]],
        dtype=jnp.int64,
    )
    codes = morton_encode_integer(coords, depth=10)
    env_ids = jnp.asarray([2, 0, 1, 2, 0, 1], dtype=jnp.int32)
    packed = pack_env_morton_keys(env_ids, codes, env_bits=16, code_bits=30)
    assert packed.dtype == jnp.uint64

    order = np.argsort(np.asarray(packed))
    sorted_envs = np.asarray(env_ids)[order]
    sorted_codes = np.asarray(codes)[order]
    # Environments are grouped strictly monotonically with zero cross-env interleaving.
    assert np.all(sorted_envs[:-1] <= sorted_envs[1:])
    for env in (0, 1, 2):
        env_codes = sorted_codes[sorted_envs == env]
        assert np.all(env_codes[:-1] <= env_codes[1:])

    # Multi-env ordered AABB bounds: zero cross-env overlap + full-span shared actor.
    actor_envs = jnp.asarray([0, 0, 1, 1, 1023, -1], dtype=jnp.int32)
    lowers = jnp.asarray(
        [
            [-1.0, -1.0, -1.0],
            [-0.5, -0.5, -0.5],
            [-1.0, -1.0, -1.0],
            [5.0, 5.0, 5.0],
            [-1.0, -1.0, -1.0],
            [-10.0, -10.0, -0.1],
        ],
        dtype=jnp.float32,
    )
    uppers = jnp.asarray(
        [
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
            [6.0, 6.0, 6.0],
            [1.0, 1.0, 1.0],
            [10.0, 10.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    p_lo, p_hi = pack_env_ordered_bounds(
        actor_envs, lowers, uppers, env_bits=10, shift_bits=10, shared_env_id=-1
    )
    p_lo_np = np.asarray(p_lo)
    p_hi_np = np.asarray(p_hi)

    def overlaps(i: int, j: int) -> bool:
        return bool(np.all((p_lo_np[i] <= p_hi_np[j]) & (p_lo_np[j] <= p_hi_np[i])))

    # Same-env overlapping actors intersect; same-env disjoint actors do not.
    assert overlaps(0, 1)
    assert not overlaps(2, 3)
    # Identical coordinates in different environments NEVER overlap.
    assert not overlaps(0, 2)
    assert not overlaps(0, 4)
    assert not overlaps(2, 4)
    # Shared actor (index 5, env_id == -1) spans [0, 0xFFFFFFFF] and overlaps every env.
    np.testing.assert_array_equal(p_lo_np[5], np.zeros((3,), dtype=np.uint32))
    np.testing.assert_array_equal(
        p_hi_np[5], np.full((3,), np.uint32(0xFFFFFFFF), dtype=np.uint32)
    )
    for idx in range(5):
        assert overlaps(5, idx)
