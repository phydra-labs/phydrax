import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.graph import (
    mesh_to_geometry_graph,
    mesh_to_graph,
    point_cloud_to_graph,
)


class _DummyGeometry:
    def __init__(self) -> None:
        self.mesh_vertices = jnp.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        self.mesh_faces = jnp.array([[0, 1, 2]], dtype=jnp.int32)


def test_mesh_to_graph_bidirected_triangle() -> None:
    geom = _DummyGeometry()
    graph = mesh_to_graph(geom.mesh_vertices, geom.mesh_faces)
    assert graph.num_nodes == 3
    assert graph.num_edges == 6
    assert graph.nodes.shape == (3, 3)
    assert graph.edges.shape == (6, 3)


def test_mesh_to_graph_distance_edges() -> None:
    geom = _DummyGeometry()
    graph = mesh_to_graph(geom.mesh_vertices, geom.mesh_faces, edge_features="distance")
    assert graph.num_nodes == 3
    assert graph.num_edges == 6
    assert graph.edges.shape == (6, 1)


def test_mesh_to_graph_geometry_features() -> None:
    geom = _DummyGeometry()
    graph = mesh_to_graph(
        geom.mesh_vertices,
        geom.mesh_faces,
        node_features="geometry",
        edge_features="geometry",
    )

    assert set(graph.nodes) == {"area", "is_boundary", "normal", "positions"}
    assert set(graph.edges) == {
        "distance",
        "face_count",
        "is_boundary",
        "relative",
        "unit",
    }
    assert graph.nodes["positions"].shape == (3, 3)
    assert graph.nodes["normal"].shape == (3, 3)
    assert graph.nodes["area"].shape == (3, 1)
    assert jnp.allclose(graph.nodes["area"][:, 0], jnp.full((3,), 1.0 / 6.0))
    assert jnp.allclose(
        graph.nodes["normal"], jnp.tile(jnp.array([[0.0, 0.0, 1.0]]), (3, 1))
    )
    assert jnp.all(graph.nodes["is_boundary"])
    assert graph.edges["distance"].shape == (6, 1)
    assert jnp.all(graph.edges["is_boundary"])


def test_mesh_to_geometry_graph_exposes_boundary_components() -> None:
    geom = _DummyGeometry()
    bundle = mesh_to_geometry_graph(geom.mesh_vertices, geom.mesh_faces)

    assert bundle.graph.num_nodes == 3
    assert jnp.allclose(bundle.boundary_nodes, jnp.array([0, 1, 2], dtype=jnp.int32))
    assert bundle.interior_nodes.shape == (0,)
    assert bundle.boundary_edges.shape == (6,)
    assert bundle.interface_edges.shape == (0,)

    domain = phx.domain.GraphDomain(bundle.graph)
    component = domain.component({"graph": bundle.boundary_nodes_component()})
    batch = component.sample(
        phx.domain.PointSampling(3, layout=phx.domain.SampleLayout((("graph",),)))
    )

    assert jnp.allclose(jnp.asarray(batch["graph"]["positions"].data), geom.mesh_vertices)


def test_mesh_to_geometry_graph_marks_shared_interface_edges() -> None:
    vertices = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = jnp.array([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)

    bundle = mesh_to_geometry_graph(vertices, faces)

    assert bundle.graph.num_edges == 10
    assert bundle.interface_edges.shape == (2,)
    assert jnp.all(bundle.graph.edges["face_count"][bundle.interface_edges, 0] == 2)
    assert jnp.all(bundle.graph.edges["is_boundary"][bundle.boundary_edges, 0])


def test_point_cloud_to_graph_knn_geometry_features() -> None:
    points = jnp.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [3.0, 0.0],
        ]
    )
    graph = point_cloud_to_graph(points, k=1, edge_features="geometry")
    assert graph.receivers is not None

    assert graph.num_nodes == 3
    assert graph.num_edges == 3
    assert graph.nodes.shape == (3, 2)
    assert graph.edges["relative"].shape == (3, 2)
    assert graph.edges["distance"].shape == (3, 1)
    assert jnp.allclose(jnp.sort(graph.receivers), jnp.array([0, 1, 2], dtype=jnp.int32))


@pytest.mark.parametrize(
    "radius", [0.0, 0.5], ids=["knn-outside-radius", "inclusive-radius"]
)
@pytest.mark.parametrize("include_self", [False, True], ids=["no-self", "self"])
def test_point_cloud_union_preserves_exact_edges_and_lexicographic_order(
    include_self: bool,
    radius: float,
) -> None:
    points = np.asarray([[0.0], [0.5], [-0.5], [0.0]], dtype=np.float64)
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    expected: set[tuple[int, int]] = set()
    for receiver in range(points.shape[0]):
        candidates = [
            sender
            for sender in range(points.shape[0])
            if include_self or sender != receiver
        ]
        expected.update(
            (sender, receiver)
            for sender in candidates
            if distance[receiver, sender] <= radius
        )
        chosen = sorted(
            candidates, key=lambda sender: (distance[receiver, sender], sender)
        )[:2]
        expected.update((sender, receiver) for sender in chosen)
    graph = point_cloud_to_graph(points, radius=radius, k=2, add_self_edges=include_self)
    assert graph.senders is not None
    assert graph.receivers is not None
    np.testing.assert_array_equal(
        np.column_stack((graph.senders, graph.receivers)),
        np.asarray(sorted(expected), dtype=np.int32),
    )
