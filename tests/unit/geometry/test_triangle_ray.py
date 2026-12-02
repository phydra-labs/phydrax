#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from phydrax._cuda_native import CudaNativeUnavailableError, load_cuda_component
from phydrax._execution_plan import ExecutionAdmissionError
from phydrax._meshcore import meshcore_available
from phydrax.geometry import _triangle_ray
from phydrax.geometry._triangle_ray import (
    intersect_triangle_rays,
    prepare_triangle_ray_query,
    refit_triangle_ray_geometry,
    TriangleRayAcceleration,
    TriangleRayIntersectionStatus,
    TriangleRayPrecisionMode,
    TriangleRayQueryPlan,
)


def _cube_mesh() -> tuple[jax.Array, jax.Array]:
    vertices = jnp.asarray(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
    )
    triangles = jnp.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=jnp.int32,
    )
    return vertices, triangles


def test_bvh_matches_exhaustive_for_ten_thousand_deterministic_rays() -> None:
    vertices, triangles = _cube_mesh()
    entity_ids = jnp.repeat(jnp.arange(6, dtype=jnp.int32), 2)
    common = dict(entity_ids=entity_ids, leaf_size=2, traversal_stack_capacity=16)
    bvh = prepare_triangle_ray_query(
        # ty: ignore[invalid-argument-type]
        TriangleRayQueryPlan(vertices, triangles, acceleration="bvh", **common)
    )
    exhaustive = prepare_triangle_ray_query(
        # ty: ignore[invalid-argument-type]
        TriangleRayQueryPlan(vertices, triangles, acceleration="exhaustive", **common)
    )
    keys = jax.random.split(jax.random.key(3419), 2)
    origins = 4.0 * jax.random.normal(keys[0], (10_000, 3))
    targets = 0.5 * jax.random.normal(keys[1], (10_000, 3))
    directions = targets - origins
    accelerated = intersect_triangle_rays(bvh, origins, directions)
    reference = intersect_triangle_rays(exhaustive, origins, directions)

    np.testing.assert_array_equal(accelerated.status, reference.status)
    np.testing.assert_array_equal(
        accelerated.entity_ids[accelerated.successful],
        reference.entity_ids[reference.successful],
    )
    np.testing.assert_allclose(
        accelerated.intersection.distances[accelerated.successful],
        reference.intersection.distances[reference.successful],
        rtol=2e-6,
        atol=2e-6,
    )
    assert bool(jnp.all(accelerated.triangle_tests <= triangles.shape[0]))


def test_shared_edge_ties_require_one_physical_entity() -> None:
    vertices = jnp.asarray(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]
    )
    triangles = jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)
    origin = jnp.asarray([[0.0, 0.0, 1.0]])
    direction = jnp.asarray([[0.0, 0.0, -1.0]])
    shared = prepare_triangle_ray_query(
        TriangleRayQueryPlan(vertices, triangles, entity_ids=jnp.asarray([7, 7]))
    )
    distinct = prepare_triangle_ray_query(
        TriangleRayQueryPlan(vertices, triangles, entity_ids=jnp.asarray([7, 8]))
    )

    shared_hit = intersect_triangle_rays(shared, origin, direction)
    distinct_hit = intersect_triangle_rays(distinct, origin, direction)
    assert int(shared_hit.status[0]) == int(TriangleRayIntersectionStatus.SUCCESS)
    assert int(shared_hit.tie_count[0]) == 2
    assert int(shared_hit.entity_ids[0]) == 7
    assert int(distinct_hit.status[0]) == int(TriangleRayIntersectionStatus.AMBIGUOUS_HIT)
    assert not bool(distinct_hit.intersection.valid[0])


def test_vertex_hit_orientation_and_rigid_transform_covariance() -> None:
    vertices = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    triangles = jnp.asarray([[0, 1, 2]], dtype=jnp.int32)
    origin = jnp.asarray([[0.0, 0.0, 2.0]])
    direction = jnp.asarray([[0.0, 0.0, -2.0]])
    base = prepare_triangle_ray_query(TriangleRayQueryPlan(vertices, triangles))
    base_hit = intersect_triangle_rays(base, origin, direction)

    angle = 0.37
    rotation = jnp.asarray(
        [
            [jnp.cos(angle), -jnp.sin(angle), 0.0],
            [jnp.sin(angle), jnp.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    translation = jnp.asarray([2.0, -3.0, 0.7])
    transformed_vertices = vertices @ rotation.T + translation
    transformed_origin = origin @ rotation.T + translation
    transformed_direction = direction @ rotation.T
    transformed = prepare_triangle_ray_query(
        TriangleRayQueryPlan(transformed_vertices, triangles)
    )
    transformed_hit = intersect_triangle_rays(
        transformed, transformed_origin, transformed_direction
    )

    assert bool(base_hit.successful[0])
    assert bool(base_hit.front_facing[0])
    np.testing.assert_allclose(
        transformed_hit.intersection.points[0],
        base_hit.intersection.points[0] @ rotation.T + translation,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        transformed_hit.oriented_normals[0],
        base_hit.oriented_normals[0] @ rotation.T,
        atol=2e-6,
    )


def test_origin_on_surface_is_not_positionally_nudged_and_capacity_is_explicit() -> None:
    vertices, triangles = _cube_mesh()
    exact = prepare_triangle_ray_query(
        TriangleRayQueryPlan(vertices, triangles, entity_ids=jnp.repeat(jnp.arange(6), 2))
    )
    self_query = intersect_triangle_rays(
        exact,
        jnp.asarray([[0.0, 0.0, 1.0]]),
        jnp.asarray([[0.0, 0.0, 1.0]]),
    )
    assert int(self_query.status[0]) == int(TriangleRayIntersectionStatus.MISS)

    exhausted = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            leaf_size=1,
            traversal_stack_capacity=1,
        )
    )
    exhausted_hit = intersect_triangle_rays(
        exhausted,
        jnp.asarray([[0.0, 0.0, 3.0]]),
        jnp.asarray([[0.0, 0.0, -1.0]]),
    )
    assert exhausted.required_stack_capacity > exhausted.traversal_stack_capacity
    assert int(exhausted_hit.status[0]) == int(
        TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED
    )
    assert not bool(exhausted_hit.successful[0])


@pytest.mark.strict_jax
def test_while_loop_bvh_matches_exhaustive_and_supports_jvp_vjp() -> None:
    vertices, triangles = _cube_mesh()
    entity_ids = jnp.repeat(jnp.arange(6, dtype=jnp.int32), 2)
    bvh = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            entity_ids=entity_ids,
            leaf_size=2,
            traversal_stack_capacity=16,
            acceleration="bvh",
        )
    )
    exhaustive = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            entity_ids=entity_ids,
            leaf_size=2,
            traversal_stack_capacity=16,
            acceleration="exhaustive",
        )
    )
    k0, k1 = jax.random.split(jax.random.key(4242), 2)
    origins = 3.5 * jax.random.normal(k0, (512, 3), dtype=jnp.float64)
    targets = 0.4 * jax.random.normal(k1, (512, 3), dtype=jnp.float64)
    directions = targets - origins

    # Jitted call exercises the JAX while_loop BVH route (not host meshcore).
    jitted_bvh = eqx.filter_jit(intersect_triangle_rays)(bvh, origins, directions)
    native_bvh = intersect_triangle_rays(bvh, origins, directions)
    reference = intersect_triangle_rays(exhaustive, origins, directions)

    np.testing.assert_array_equal(jitted_bvh.status, reference.status)
    np.testing.assert_array_equal(native_bvh.status, reference.status)
    np.testing.assert_allclose(
        jitted_bvh.intersection.distances[jitted_bvh.successful],
        reference.intersection.distances[reference.successful],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        native_bvh.intersection.distances[native_bvh.successful],
        reference.intersection.distances[reference.successful],
        rtol=1e-12,
        atol=1e-12,
    )

    # Interior ray hitting top face z = +1 at (0.15, -0.2, 1.0): verify JVP and VJP
    # wrt origin, direction, and refitted vertices against central finite differences.
    o0 = jnp.asarray([[0.15, -0.2, 4.0]], dtype=jnp.float64)
    d0 = jnp.asarray([[0.05, -0.03, -1.0]], dtype=jnp.float64)
    v0 = vertices.astype(jnp.float64)

    weights = jnp.asarray([[1.3, -0.7, 2.1]], dtype=jnp.float64)

    def scalar_loss_bvh(v: jax.Array, o: jax.Array, d: jax.Array) -> jax.Array:
        geom = refit_triangle_ray_geometry(bvh, v, geometry_id="ad-test")
        res = intersect_triangle_rays(bvh, o, d, geometry=geom)
        return jnp.sum(res.intersection.points * weights) + (
            0.5 * jnp.sum(res.intersection.distances)
        )

    def scalar_loss_exhaustive(v: jax.Array, o: jax.Array, d: jax.Array) -> jax.Array:
        geom = refit_triangle_ray_geometry(exhaustive, v, geometry_id="ad-test")
        res = intersect_triangle_rays(exhaustive, o, d, geometry=geom)
        return jnp.sum(res.intersection.points * weights) + (
            0.5 * jnp.sum(res.intersection.distances)
        )

    grads_bvh = jax.grad(scalar_loss_bvh, argnums=(0, 1, 2))(v0, o0, d0)
    grads_ref = jax.grad(scalar_loss_exhaustive, argnums=(0, 1, 2))(v0, o0, d0)
    for gb, gr in zip(grads_bvh, grads_ref, strict=True):
        np.testing.assert_allclose(gb, gr, rtol=1e-11, atol=1e-11)

    dv = jnp.zeros_like(v0).at[4, 2].set(0.3).at[5, 2].set(-0.2)
    do = jnp.asarray([[0.1, -0.2, 0.4]], dtype=jnp.float64)
    dd = jnp.asarray([[-0.05, 0.08, 0.02]], dtype=jnp.float64)
    _val, jvp_bvh = jax.jvp(scalar_loss_bvh, (v0, o0, d0), (dv, do, dd))
    eps = 1e-7
    fd = (
        scalar_loss_bvh(v0 + eps * dv, o0 + eps * do, d0 + eps * dd)
        - scalar_loss_bvh(v0 - eps * dv, o0 - eps * do, d0 - eps * dd)
    ) / (2.0 * eps)
    np.testing.assert_allclose(jvp_bvh, fd, rtol=1e-7, atol=1e-7)
    vjp_dot = (
        jnp.sum(grads_bvh[0] * dv)
        + jnp.sum(grads_bvh[1] * do)
        + jnp.sum(grads_bvh[2] * dd)
    )
    np.testing.assert_allclose(vjp_dot, jvp_bvh, rtol=1e-11, atol=1e-11)


@pytest.mark.strict_jax
def test_hit_mode_any_precision_fp64_refined_statuses_and_cuda_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertices, triangles = _cube_mesh()
    entity_ids = jnp.repeat(jnp.arange(6, dtype=jnp.int32), 2)

    # 1. hit_mode="any" with max_distances (shadow ray occluded vs clear).
    any_plan = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            entity_ids=entity_ids,
            leaf_size=2,
            hit_mode="any",
        )
    )
    origins = jnp.asarray([[0.0, 0.0, 4.0], [0.0, 0.0, 4.0]], dtype=jnp.float64)
    directions = jnp.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=jnp.float64)
    max_dists = jnp.asarray([5.0, 2.0], dtype=jnp.float64)
    any_jax = eqx.filter_jit(intersect_triangle_rays)(
        any_plan, origins, directions, max_distances=max_dists
    )
    any_native = intersect_triangle_rays(
        any_plan, origins, directions, max_distances=max_dists
    )
    for res in (any_jax, any_native):
        assert int(res.status[0]) == int(TriangleRayIntersectionStatus.SUCCESS)
        assert int(res.status[1]) == int(TriangleRayIntersectionStatus.MISS)

    # 2. max_traversal_steps cap and invalid ray statuses.
    capped = prepare_triangle_ray_query(
        TriangleRayQueryPlan(vertices, triangles, leaf_size=1, max_traversal_steps=1)
    )
    edge_origins = jnp.asarray(
        [[0.0, 0.0, 4.0], [jnp.nan, 0.0, 4.0], [0.0, 0.0, 4.0]], dtype=jnp.float64
    )
    edge_dirs = jnp.asarray(
        [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]], dtype=jnp.float64
    )
    edge_jax = eqx.filter_jit(intersect_triangle_rays)(capped, edge_origins, edge_dirs)
    edge_native = intersect_triangle_rays(capped, edge_origins, edge_dirs)
    for res in (edge_jax, edge_native):
        assert int(res.status[0]) == int(
            TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED
        )
        assert int(res.status[1]) == int(TriangleRayIntersectionStatus.NONFINITE_INPUT)
        assert int(res.status[2]) == int(
            TriangleRayIntersectionStatus.DEGENERATE_DIRECTION
        )

    # 3. precision_mode="fp64-refined" on float32 BVH mesh improves hit accuracy.
    v32 = vertices.astype(jnp.float32)
    native32 = prepare_triangle_ray_query(
        TriangleRayQueryPlan(v32, triangles, precision_mode="native")
    )
    refined = prepare_triangle_ray_query(
        TriangleRayQueryPlan(v32, triangles, precision_mode="fp64-refined")
    )
    far_origin = jnp.asarray([[0.125, -0.25, 1.0e5 + 1.0]], dtype=jnp.float64)
    far_dir = jnp.asarray([[0.0, 0.0, -1.0]], dtype=jnp.float64)
    res_refined = eqx.filter_jit(intersect_triangle_rays)(refined, far_origin, far_dir)
    res_native32 = eqx.filter_jit(intersect_triangle_rays)(native32, far_origin, far_dir)
    assert res_refined.intersection.distances.dtype == jnp.float64
    assert res_native32.intersection.distances.dtype == jnp.float32
    np.testing.assert_allclose(
        float(res_refined.intersection.distances[0]), 1.0e5, atol=1e-10
    )

    # Refuses fp64-refined when x64 is disabled.
    monkeypatch.setattr(_triangle_ray, "x64_enabled", lambda: False)
    with pytest.raises(ValueError, match="x64"):
        TriangleRayQueryPlan(v32, triangles, precision_mode="fp64-refined")
    monkeypatch.setattr(_triangle_ray, "x64_enabled", lambda: True)

    if jax.default_backend() == "cpu":
        cuda_plan = prepare_triangle_ray_query(
            TriangleRayQueryPlan(vertices, triangles, acceleration="native-cuda")
        )
        with pytest.raises(ExecutionAdmissionError, match="native-cuda"):
            intersect_triangle_rays(cuda_plan, origins[:1], directions[:1])


@pytest.mark.strict_jax
def test_triangle_ray_preserves_entity_labels_and_admits_barycentric_fringe() -> None:
    vertices = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    triangles = jnp.asarray([[0, 1, 2]], dtype=jnp.int32)
    with pytest.raises(ValueError, match="int32"):
        TriangleRayQueryPlan(
            vertices, triangles, entity_ids=np.asarray([2**32 + 7], dtype=np.uint64)
        )
    label = np.iinfo(np.int32).max
    plan = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            entity_ids=np.asarray([label], dtype=np.int32),
            barycentric_tolerance=0.01,
        )
    )
    origin = jnp.asarray([-0.005, 0.25, 2.0], dtype=vertices.dtype)
    direction = jnp.asarray([0.0, 0.0, -1e200], dtype=vertices.dtype)
    for moving in (False, True):
        geometry = (
            refit_triangle_ray_geometry(plan, vertices, geometry_id="fringe")
            if moving
            else None
        )
        for query in (intersect_triangle_rays, eqx.filter_jit(intersect_triangle_rays)):
            hit = query(plan, origin, direction, geometry=geometry)
            assert int(hit.status) == TriangleRayIntersectionStatus.SUCCESS
            assert int(hit.entity_ids) == label
            np.testing.assert_allclose(hit.barycentric_coordinates, [0.755, -0.005, 0.25])


def _assert_global_tie_cohort(
    acceleration: TriangleRayAcceleration,
    *,
    compiled: bool,
) -> None:
    depths = np.asarray([2.1875, 2.09375, 2.0, 6.0], dtype=np.float64)
    vertices = np.tile(
        np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
        (depths.size, 1),
    )
    vertices[:, 2] = -np.repeat(depths, 3)
    faces = np.arange(vertices.shape[0], dtype=np.int32).reshape((-1, 3))
    entities = np.asarray([8, 7, 7, 9], dtype=np.int32)
    origins = jnp.asarray(
        [[0.25, 0.25, 0.0], [0.25, 0.25, 2.0], [0.25, 0.25, -7.0]],
        dtype=jnp.float64,
    )
    directions = jnp.asarray([[0, 0, -1], [0, 0, -1], [0, 0, 1]], dtype=jnp.float64)
    query = (
        eqx.filter_jit(intersect_triangle_rays) if compiled else intersect_triangle_rays
    )

    # The first three depths form a chain of near neighbors. The band at 2
    # excludes the deepest of the three, whereas at 4 it includes all three.
    for leaf_size, order in (
        (1, (0, 1, 2, 3)),
        (2, (2, 3, 0, 1)),
        (4, (3, 0, 1, 2)),
    ):
        permutation = np.asarray(order, dtype=np.int32)
        prepared = prepare_triangle_ray_query(
            TriangleRayQueryPlan(
                vertices,
                faces[permutation],
                entity_ids=entities[permutation],
                tie_tolerance=0.0625,
                leaf_size=leaf_size,
                acceleration=acceleration,
            )
        )
        exhaustive = prepare_triangle_ray_query(
            TriangleRayQueryPlan(
                vertices,
                faces[permutation],
                entity_ids=entities[permutation],
                tie_tolerance=0.0625,
                acceleration="exhaustive",
            )
        )
        result = query(prepared, origins, directions)
        reference = intersect_triangle_rays(exhaustive, origins, directions)
        winner = min(order.index(1), order.index(2))
        np.testing.assert_array_equal(
            result.status,
            [
                TriangleRayIntersectionStatus.SUCCESS,
                TriangleRayIntersectionStatus.AMBIGUOUS_HIT,
                TriangleRayIntersectionStatus.SUCCESS,
            ],
        )
        np.testing.assert_array_equal(result.status, reference.status)
        np.testing.assert_array_equal(result.tie_count, [2, 3, 1])
        np.testing.assert_array_equal(result.tie_count, reference.tie_count)
        np.testing.assert_array_equal(
            result.triangle_indices, [winner, -1, order.index(3)]
        )
        np.testing.assert_array_equal(result.triangle_indices, reference.triangle_indices)
        np.testing.assert_array_equal(result.entity_ids, [7, -1, 9])
        np.testing.assert_allclose(
            result.uniqueness_margin, [depths[0] - depths[order[winner]], 0.0, 3.8125]
        )
        np.testing.assert_allclose(result.uniqueness_margin, reference.uniqueness_margin)

    for budget in (1, 2):
        capped = prepare_triangle_ray_query(
            TriangleRayQueryPlan(
                vertices,
                faces,
                entity_ids=entities,
                leaf_size=4,
                tie_tolerance=0.0625,
                acceleration=acceleration,
                max_traversal_steps=budget,
            )
        )
        result = query(capped, origins[::2], directions[::2])
        first_status = (
            TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED
            if budget == 1
            else TriangleRayIntersectionStatus.SUCCESS
        )
        np.testing.assert_array_equal(
            result.status, [first_status, TriangleRayIntersectionStatus.SUCCESS]
        )
        np.testing.assert_array_equal(
            result.triangle_indices, [-1 if budget == 1 else 1, 3]
        )
        np.testing.assert_array_equal(result.tie_count, [0 if budget == 1 else 2, 1])
        np.testing.assert_array_equal(result.traversal_steps, [budget, 1])
        np.testing.assert_array_equal(result.triangle_tests, [4 * budget, 4])


@pytest.mark.strict_jax
def test_jax_triangle_ties_are_global_and_share_the_step_budget() -> None:
    _assert_global_tie_cohort("bvh", compiled=True)


@pytest.mark.strict_jax
def test_meshcore_triangle_ties_are_global_and_share_the_step_budget() -> None:
    if not meshcore_available():
        pytest.skip("phydrax-meshcore is not installed")
    _assert_global_tie_cohort("bvh", compiled=False)


def _require_native_cuda_rays() -> None:
    if jax.default_backend() == "cpu":
        pytest.skip("CUDA must be the default JAX backend")
    try:
        load_cuda_component("ray_trace")
    except CudaNativeUnavailableError as error:
        pytest.skip(str(error))


@pytest.mark.cuda_native
@pytest.mark.strict_jax
def test_native_cuda_triangle_ties_are_global_and_share_the_step_budget() -> None:
    _require_native_cuda_rays()
    _assert_global_tie_cohort("native-cuda", compiled=True)


@pytest.mark.cuda_native
@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("dtype", "precision"), [(jnp.float64, "native"), (jnp.float32, "fp64-refined")]
)
def test_native_cuda_triangle_traversal_and_refinement(
    dtype: DTypeLike,
    precision: TriangleRayPrecisionMode,
) -> None:
    _require_native_cuda_rays()
    vertices = jnp.asarray(
        [
            [-1, -1, 0],
            [1, -1, 0],
            [1, 1, 0],
            [-1, 1, 0],
            [-1, -1, -2],
            [1, -1, -2],
            [1, 1, -2],
        ],
        dtype=dtype,
    )
    triangles = jnp.asarray([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=jnp.int32)
    labels = jnp.asarray([7, 7, 9], dtype=jnp.int32)
    native = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            entity_ids=labels,
            precision_mode=precision,
            acceleration="native-cuda",
        )
    )
    portable = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices, triangles, entity_ids=labels, precision_mode=precision
        )
    )
    origins = jnp.asarray(
        [[0, 0, 1], [0, 0, 1], [3, 3, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]],
        dtype=jnp.float64,
    )
    directions = jnp.asarray(
        [[0, 0, -4], [0, 0, -4], [0, 0, -4], [0, 0, -4], [0, 0, 0], [0, 0, -4]],
        dtype=jnp.float64,
    )
    limits = jnp.asarray(
        [jnp.inf, 1.0, jnp.inf, -1.0, jnp.inf, jnp.nan], dtype=jnp.float64
    )
    query = eqx.filter_jit(intersect_triangle_rays)
    result = query(native, origins, directions, max_distances=limits)
    expected = query(portable, origins, directions, max_distances=limits)
    np.testing.assert_array_equal(result.status, [0, 0, 1, 1, 3, 2])
    np.testing.assert_array_equal(result.triangle_indices, [0, 0, -1, -1, -1, -1])
    np.testing.assert_array_equal(result.tie_count, [2, 2, 0, 0, 0, 0])
    np.testing.assert_allclose(result.uniqueness_margin[:2], [2.0, np.inf])
    for actual, reference in zip(
        jax.tree.leaves(result), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(actual, reference, atol=1e-12)
    assert result.intersection.distances.devices() == {jax.devices()[0]}

    for stack, steps in ((1, 16), (16, 1)):
        capped = prepare_triangle_ray_query(
            TriangleRayQueryPlan(
                vertices,
                triangles,
                precision_mode=precision,
                acceleration="native-cuda",
                leaf_size=1,
                traversal_stack_capacity=stack,
                max_traversal_steps=steps,
            )
        )
        exhausted = query(capped, origins[0], directions[0])
        assert (
            int(exhausted.status)
            == TriangleRayIntersectionStatus.TRAVERSAL_CAPACITY_EXHAUSTED
        )
        assert int(exhausted.triangle_indices) == -1
        assert int(exhausted.traversal_steps) == 1

    ambiguous_plan = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices, triangles, precision_mode=precision, acceleration="native-cuda"
        )
    )
    ambiguous = query(ambiguous_plan, origins[0], directions[0])
    assert int(ambiguous.status) == TriangleRayIntersectionStatus.AMBIGUOUS_HIT
    assert int(ambiguous.triangle_indices) == -1
    assert int(ambiguous.tie_count) == 2
    invalid = refit_triangle_ray_geometry(
        native, jnp.zeros_like(vertices), geometry_id="invalid"
    )
    rejected = query(native, origins[0], directions[0], geometry=invalid)
    assert int(rejected.status) == TriangleRayIntersectionStatus.INVALID_GEOMETRY
    assert int(rejected.traversal_steps) == 0

    any_hit = prepare_triangle_ray_query(
        TriangleRayQueryPlan(
            vertices,
            triangles,
            precision_mode=precision,
            acceleration="native-cuda",
            hit_mode="any",
        )
    )
    unbounded = query(any_hit, origins[0], directions[0])
    assert int(unbounded.status) == TriangleRayIntersectionStatus.SUCCESS
    assert int(unbounded.tie_count) == 1
    assert int(unbounded.triangle_tests) == 1

    @jax.jit
    def distance(offset: jax.Array) -> jax.Array:
        shifted = vertices.at[:, 2].add(offset.astype(vertices.dtype))
        geometry = refit_triangle_ray_geometry(native, shifted, geometry_id="translated")
        origin = jnp.asarray([0.6, -0.2, 1.5], dtype=jnp.float64)
        direction = jnp.asarray([0.2, -0.1, -2.0], dtype=jnp.float64)
        return intersect_triangle_rays(
            native, origin, direction, geometry=geometry
        ).intersection.distances

    offset = jnp.asarray(0.25, dtype=jnp.float64)
    slope = -np.sqrt(4.05) / 2.0
    value, tangent = jax.jvp(distance, (offset,), (jnp.ones_like(offset),))
    np.testing.assert_allclose(value, -1.25 * slope, atol=1e-12)
    np.testing.assert_allclose(tangent, slope, atol=1e-7)
    np.testing.assert_allclose(jax.grad(distance)(offset), slope, atol=1e-7)
