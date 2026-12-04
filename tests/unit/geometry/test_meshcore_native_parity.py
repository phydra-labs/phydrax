#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._bvh import bvh_nearest_items, BVHBuildPolicy, host_tree_arrays, prepare_bvh
from phydrax._bvh_native import bvh_query_nearest_points
from phydrax._interpolation import bezier_refinement
from phydrax._meshcore import (
    _codecs,
    _splines,
    _wave2_meshing,
    meshcore_available,
    meshcore_exact_domain,
    points_in_tetrahedra,
)
from phydrax.interchange._mesh_openfoam import _parse_points, OpenFoamInteropPolicy


pytestmark = [
    pytest.mark.meshcore,
    pytest.mark.skipif(not meshcore_available(), reason="native meshcore is unavailable"),
]


@pytest.mark.parametrize("k", (2, 6))
def test_native_point_bvh_matches_jax_for_ties_padding_and_nan(k: int) -> None:
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    queries = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [np.nan, 0.0, 0.0]])
    bvh = prepare_bvh(
        points, points, policy=BVHBuildPolicy(leaf_size=1), dtype=jnp.float64
    )
    native = bvh_query_nearest_points(host_tree_arrays(bvh), points, queries, k=k)
    reference = jax.jit(lambda q: bvh_nearest_items(bvh, q, k=k, query_batch_capacity=4))(
        queries
    )

    np.testing.assert_array_equal(native.indices, reference.items)
    np.testing.assert_array_equal(native.distance_squared, reference.distance_squared)
    np.testing.assert_array_equal(native.indices[0], [0, 2, 1, 3, -1, -1][:k])
    np.testing.assert_array_equal(native.indices[1], [0, 1, 2, 3, -1, -1][:k])
    assert np.all(native.indices[2] == -1)
    assert np.all(np.isposinf(native.distance_squared[2]))


@pytest.mark.parametrize("bounded", (False, True))
def test_native_bezier_spans_match_python_across_knot_discontinuity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bounded: bool
) -> None:
    knots = np.array([0.0] * 4 + [0.13] + [0.37] * 3 + [0.64] * 4 + [0.87] + [1.0] * 4)
    controls = np.random.default_rng(11).standard_normal((2, knots.size - 4, 3))
    axis_first = np.moveaxis(controls, 1, 0)
    if bounded:
        lower = np.nextafter(controls, -np.inf)
        upper = np.nextafter(controls, np.inf)
        native = _splines.bspline_bezier_extract_interval(
            knots, np.moveaxis(lower, 1, 0), np.moveaxis(upper, 1, 0), 3
        )
    else:
        lower, upper = controls, None
        native = _splines.bspline_bezier_extract_f64(knots, axis_first, 3)
    assert native is not None
    *native_pieces, native_spans = native

    monkeypatch.setenv("PHYDRAX_MESHCORE_LIBRARY", str(tmp_path / "missing-meshcore"))
    *python_pieces, python_spans = bezier_refinement(
        lower, knots, 3, 1, control_upper=upper
    )
    np.testing.assert_array_equal(native_spans, python_spans)
    for native_part, python_part in zip(native_pieces, python_pieces, strict=True):
        np.testing.assert_array_equal(
            np.moveaxis(native_part, 1, 2).view(np.uint64), python_part.view(np.uint64)
        )


def test_native_openfoam_points_match_python_parser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"""FoamFile
{
    format ascii;
    class vectorField;
    object points;
}
3 // xyz points
(
    (1.25 -0 17.0e-8)
    /* varied precision */ (0.12345678901234567 -2.5e100 3.25E-100)
    (0 0 0)
)
"""
    policy = OpenFoamInteropPolicy()
    native = _codecs.openfoam_parse_points(payload, policy.maximum_vertices)
    assert native is not None
    assert native.error_kind == _codecs.MeshIoErrorKind.NONE
    monkeypatch.setenv("PHYDRAX_MESHCORE_LIBRARY", str(tmp_path / "missing-meshcore"))
    python_points, python_format = _parse_points(payload, policy)
    assert python_format == "ascii"
    np.testing.assert_array_equal(
        native.points.view(np.uint64), python_points.view(np.uint64)
    )


def test_native_tetrahedron_handles_one_ulp_from_face_in_both_orientations() -> None:
    tetrahedron = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    points = np.array(
        [[x, 0.25, 0.25] for x in (np.nextafter(0.5, 0.0), 0.5, np.nextafter(0.5, 1.0))]
    )
    for order in ([0, 1, 2, 3], [0, 2, 1, 3]):
        tetrahedra = np.broadcast_to(tetrahedron[order], (len(points), 4, 3))
        np.testing.assert_array_equal(
            points_in_tetrahedra(points, tetrahedra), [True, True, False]
        )
        np.testing.assert_array_equal(
            points_in_tetrahedra(points, tetrahedra, strict_interior=True),
            [True, False, False],
        )


def test_native_trim_contacts_refuse_coordinates_outside_exact_domain() -> None:
    _, high = meshcore_exact_domain()
    limit = np.ldexp(1.0, high)
    bow_tie = np.array([[0.0, 0.0], [limit, limit], [0.0, limit], [limit, 0.0]])
    assert _wave2_meshing.iga_uv_loops_intersect(bow_tie, None, 0.0) is True

    outside = bow_tie.copy()
    outside[1, 0] = np.nextafter(limit, np.inf)
    assert _wave2_meshing.iga_uv_loops_intersect(outside, None, 0.0) is None
    assert _wave2_meshing.iga_uv_loops_intersect(bow_tie, outside, 0.0) is None
