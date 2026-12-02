#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    CellValidityStatus,
    certify_cell_geometry_validity,
)
from phydrax.discretization.fem import (
    AnisotropicHPattern,
    compact_hp_forest,
    ConservativeMovingInterfaceTransfer,
    FiniteElementSpec,
    GeometryOrderAdaptation,
    HybridMortarPlan,
    HybridReferenceFamily,
    HybridRefinementPlan,
    initial_finite_element_hp_topology,
    LevelSetCutQuadrature,
    NIrregularMortarPlan,
    physical_mass_projection,
    refine_anisotropic_hp_cells,
    resize_hp_forest,
    SimplexNodalFamily,
    UnfittedAggregationPlan,
)
from phydrax.exterior._algebra import map_reference_values
from phydrax.exterior._form_type import FormType, FormValueSpec


@pytest.mark.strict_jax
@pytest.mark.parametrize("x64", (False, True))
def test_linear_prism_certifies_the_exact_unit_map(x64: bool) -> None:
    with phx.config.context(phx.config.NumericsConfig(enable_x64=x64)):
        family = HybridReferenceFamily("prism", 1)
        spec = CellGeometrySpec(
            {"layer": family.finite_element()},
            {"layer": np.arange(6, dtype=np.int32)[None, :]},
            family.nodes,
        )
        certificate = certify_cell_geometry_validity(spec)
    assert certificate.all_certified
    np.testing.assert_array_equal(certificate.determinant_lower, (1.0,))
    np.testing.assert_array_equal(certificate.determinant_upper, (1.0,))
    assert float(certificate.maximum_element_coefficient_rounding_error) == 0.0


@pytest.mark.parametrize("changed_operand", ("axial", "triangle"))
def test_linear_prism_validity_refuses_changed_tabulation_operands(
    changed_operand: Literal["axial", "triangle"],
) -> None:
    family = HybridReferenceFamily("prism", 1)
    triangle = family.triangle_family
    assert triangle is not None
    if changed_operand == "axial":
        changed = eqx.tree_at(
            lambda value: value.axial_nodes, family, family.axial_nodes[::-1]
        )
    else:
        changed_triangle = eqx.tree_at(
            lambda value: value.coefficients,
            triangle,
            triangle.coefficients.at[0, 0].set(0.5),
        )
        changed = eqx.tree_at(
            lambda value: value.triangle_family, family, changed_triangle
        )
    original = family.finite_element()
    forged = changed.finite_element()
    assert forged.element_id == original.element_id
    assert not np.array_equal(
        original.tabulate(family.nodes)[0], forged.tabulate(family.nodes)[0]
    )
    routes = np.arange(6, dtype=np.int32)[None, :]
    mesh = CellMesh(family.nodes, (CellBlock("layer", "prism", routes),))

    def geometry(element: FiniteElementSpec) -> CellGeometrySpec:
        return CellGeometrySpec({"layer": element}, {"layer": routes}, mesh.coordinates)

    assert certify_cell_geometry_validity(geometry(original), mesh=mesh).all_certified
    certificate = certify_cell_geometry_validity(geometry(forged), mesh=mesh)
    assert certificate.unsupported_block_names == ("layer",)
    np.testing.assert_array_equal(
        certificate.execution_status, (CellValidityStatus.UNRESOLVED,)
    )
    np.testing.assert_array_equal(
        certificate.source_status, (CellValidityStatus.UNRESOLVED,)
    )


@pytest.mark.parametrize("kind", ("prism", "pyramid"))
def test_hybrid_tabulation_compiles_prepared_families(
    kind: Literal["prism", "pyramid"],
) -> None:
    family = HybridReferenceFamily(kind, 3)
    values, gradients = eqx.filter_jit(
        lambda prepared, points: prepared.tabulate_with_gradients(points)
    )(family, family.nodes)
    np.testing.assert_allclose(values, np.eye(family.nodes.shape[0]), atol=2.0e-8)
    np.testing.assert_allclose(np.sum(values, axis=1), 1.0, atol=2.0e-10)
    np.testing.assert_allclose(np.sum(gradients, axis=1), 0.0, atol=2.0e-9)


def _quad_mesh() -> Any:
    return CellMesh(
        jnp.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))),
        (
            CellBlock(
                "quad",
                "quadrilateral",
                jnp.asarray(((0, 1, 2, 3),), dtype=jnp.int32),
                global_ids=jnp.asarray((10,), dtype=jnp.int64),
            ),
        ),
    )


def test_anisotropic_h_resize_and_compaction_preserve_forest_geometry() -> None:
    topology, geometry = initial_finite_element_hp_topology(_quad_mesh(), (3, 2), 8)
    pattern = AnisotropicHPattern(2, (0,))
    refined = refine_anisotropic_hp_cells(
        topology,
        geometry,
        jnp.asarray((10,), dtype=jnp.int64),
        pattern,
    )
    assert refined.topology.active_count == 2
    assert np.count_nonzero(np.asarray(refined.topology.child_valid)[0]) == 2
    resized_topology, resized_geometry = resize_hp_forest(
        refined.topology, refined.geometry, 16
    )
    compacted, compacted_geometry, routes = compact_hp_forest(
        resized_topology, resized_geometry
    )
    assert compacted.capacity == 16
    assert compacted.active_count == 2
    assert compacted_geometry.geometry_id
    assert np.count_nonzero(np.asarray(routes) >= 0) == 3


def test_geometry_elevation_and_nonconforming_mortar_share_source_nodes() -> None:
    source_nodes = np.asarray(((0.0,), (1.0,)))
    target_nodes = np.asarray(((0.0,), (0.5,), (1.0,)))
    coordinates = np.asarray((((0.0, 0.0), (1.0, 0.2)),))
    adaptation = GeometryOrderAdaptation(
        source_nodes, target_nodes, (1,), (2,), coordinates
    )
    target = adaptation.apply(coordinates)
    assert target.shape == (1, 3, 2)
    assert adaptation.curvature_indicator >= 0.0

    mortar = NIrregularMortarPlan(
        source_nodes,
        (np.asarray(((0.0,), (0.25,))), np.asarray(((0.5,), (0.75,), (1.0,)))),
        (np.full((2,), 0.25), np.asarray((0.25, 0.25, 0.0))),
    )
    assert len(mortar.coarse_to_patch) == 2
    assert mortar.reproduction_error == 0.0


def test_cut_quadrature_retains_partial_volume() -> None:
    points = jnp.linspace(-1.0, 1.0, 9)[:, None]
    cut = LevelSetCutQuadrature(points, jnp.ones((9,)), points[:, 0])
    assert 0.0 < cut.volume_fraction < 1.0


def test_piola_mapping_distinguishes_circulation_and_flux() -> None:
    jacobian = jnp.asarray(((2.0, 0.0), (0.0, 3.0)))
    value = jnp.asarray((1.0, 2.0))
    covariant = map_reference_values(
        value,
        FormValueSpec(FormType(2, 1, twist="untwisted"), proxy="circulation"),
        jacobian,
    )
    contravariant = map_reference_values(
        value,
        FormValueSpec(FormType(2, 1, twist="twisted"), proxy="flux"),
        jacobian,
    )
    np.testing.assert_allclose(np.asarray(covariant), (0.5, 2.0 / 3.0))
    np.testing.assert_allclose(np.asarray(contravariant), (1.0 / 3.0, 1.0))


def test_simplex_and_hybrid_reference_families_interpolate_nodes() -> None:
    triangle = SimplexNodalFamily("triangle", 3)
    tetrahedron = SimplexNodalFamily("tetrahedron", 2)
    np.testing.assert_allclose(
        np.asarray(triangle.tabulate(triangle.nodes)[0]),
        np.eye(triangle.nodes.shape[0]),
        atol=2.0e-12,
    )
    assert tetrahedron.nodes.shape[0] == 10
    assert HybridReferenceFamily("prism", 2).nodes.shape[1] == 3
    assert HybridReferenceFamily("pyramid", 1).nodes.shape[1] == 3
    prism = HybridReferenceFamily("prism", 2)
    pyramid = HybridReferenceFamily("pyramid", 1)
    np.testing.assert_allclose(
        np.asarray(prism.tabulate(prism.nodes)),
        np.eye(prism.nodes.shape[0]),
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        np.asarray(pyramid.tabulate(pyramid.nodes)),
        np.eye(pyramid.nodes.shape[0]),
        atol=2.0e-11,
    )
    anisotropic_prism = HybridReferenceFamily("prism", (2, 3))
    assert anisotropic_prism.orders == (2, 3)
    assert anisotropic_prism.nodes.shape == (24, 3)
    np.testing.assert_allclose(
        np.asarray(anisotropic_prism.tabulate(anisotropic_prism.nodes)),
        np.eye(24),
        atol=3.0e-10,
    )
    h1_prism = anisotropic_prism.finite_element(conformity="H1")
    owned_dofs = sorted(
        dof
        for dimension in h1_prism.entity_dofs
        for entity in dimension
        for dof in entity
    )
    assert owned_dofs == list(range(24))

    for order in (2, 3):
        high_order_pyramid = HybridReferenceFamily("pyramid", order)
        expected = (order + 1) * (order + 2) * (2 * order + 3) // 6
        assert high_order_pyramid.nodes.shape == (expected, 3)
        values, gradients = high_order_pyramid.tabulate_with_gradients(
            high_order_pyramid.nodes
        )
        np.testing.assert_allclose(values, np.eye(expected), atol=2.0e-8)
        assert jnp.all(jnp.isfinite(gradients))
        h1_pyramid = high_order_pyramid.finite_element(conformity="H1")
        pyramid_dofs = sorted(
            dof
            for dimension in h1_pyramid.entity_dofs
            for entity in dimension
            for dof in entity
        )
        assert pyramid_dofs == list(range(expected))
        assert high_order_pyramid.condition_number < 1.0e8


def test_hybrid_mortar_reproduces_polynomials() -> None:

    hybrid = HybridMortarPlan(
        jnp.asarray(((0.0,), (0.5,), (1.0,))),
        jnp.asarray(((0.0,), (1.0,))),
        jnp.linspace(0.0, 1.0, 5)[:, None],
        1,
    )
    assert hybrid.reproduction_error < 1.0e-12


def test_hybrid_refinement_preserves_prism_child_maps() -> None:
    refinement = HybridRefinementPlan(
        "prism",
        (
            (jnp.asarray((0.0, 0.0, 0.0)), jnp.asarray((0.5, 1.0, 1.0))),
            (jnp.asarray((0.5, 0.0, 0.0)), jnp.asarray((1.0, 1.0, 1.0))),
        ),
    )
    assert len(refinement.child_maps) == 2


def test_unfitted_aggregation_preserves_total_content() -> None:
    aggregation = UnfittedAggregationPlan(
        jnp.asarray((0.05, 0.8)),
        jnp.asarray(((1, -1), (0, -1)), dtype=jnp.int32),
    )
    content = jnp.asarray((2.0, 3.0))
    aggregated = aggregation.aggregate(content)
    np.testing.assert_allclose(jnp.sum(aggregated), jnp.sum(content))
    np.testing.assert_allclose(np.asarray(aggregated), (0.0, 5.0))


def test_moving_interface_transfer_preserves_content() -> None:
    transfer = ConservativeMovingInterfaceTransfer(
        jnp.asarray(((1.0, 0.0), (0.0, 1.0))),
        jnp.asarray(((1.0, 0.0), (0.0, 1.0))),
        jnp.ones((2,)),
    )
    np.testing.assert_allclose(
        np.asarray(transfer.apply(jnp.asarray((2.0, 4.0)))),
        (2.0, 4.0),
    )


def test_prism_and_pyramid_reference_families_prepare_real_cell_meshes() -> None:
    prism_points = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
        )
    )
    pyramid_points = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.5, 0.5, 1.0),
        )
    )
    for kind, points in (("prism", prism_points), ("pyramid", pyramid_points)):
        family = HybridReferenceFamily(kind, 1)
        values, gradients = family.tabulate_with_gradients(family.nodes)
        np.testing.assert_allclose(values, np.eye(points.shape[0]), atol=3.0e-10)
        assert jnp.all(jnp.isfinite(gradients))
        mesh = CellMesh(
            points,
            (
                CellBlock(
                    "cells",
                    kind,
                    jnp.arange(points.shape[0], dtype=jnp.int32)[None, :],
                ),
            ),
        )
        plan = phx.discretization.FiniteElementPlan(
            mesh,
            phx.discretization.FiniteElementFieldSpec(
                "u", phx.discretization.discontinuous_element(kind, 1)
            ),
        ).prepare()
        assert plan.mesh.topological_dimension == 3
        assert plan.exterior_facet_domain.entity_indices.shape[0] == (
            5 if kind == "pyramid" else 5
        )


def test_physical_mass_projection_rejects_failed_column_solves() -> None:
    source = jnp.ones((2, 1))
    singular_target = jnp.ones((2, 2))

    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="Physical mass-projection solve failed",
    ):
        physical_mass_projection(
            source,
            singular_target,
            jnp.ones((2,)),
            jnp.ones((2,)),
        ).block_until_ready()
