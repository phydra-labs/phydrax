#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from dataclasses import replace

import numpy as np
import pytest

import phydrax as phx
from phydrax.topology._integral_sheaf import _result_id


def _circle(
    *, reverse: bool = False, inactive: bool = False
) -> phx.discretization.CellComplexTopology:
    vertices = phx.discretization.EntitySet(
        "circle:vertices",
        0,
        np.asarray([17, 19] if inactive else [17]),
        active_mask=np.asarray([True, False]) if inactive else None,
    )
    edges = phx.discretization.EntitySet("circle:edges", 1, np.asarray([41]))
    signs = (1, -1) if reverse else (-1, 1)
    relation = phx.sparse.EdgeRelation(
        np.asarray([0, 0, 1, 1] if inactive else [0, 0]),
        np.zeros(4 if inactive else 2, dtype=np.int32),
        source_size=vertices.count,
        target_size=edges.count,
        valid=np.asarray([True, True, False, True]) if inactive else None,
    )
    incidence = phx.discretization.OrientedIncidence(
        1, vertices, edges, relation, np.asarray((*signs, 0, 1) if inactive else signs)
    )
    return phx.discretization.CellComplexTopology((vertices, edges), (incidence,))


def _scalar_restrictions(
    *values: int,
) -> tuple[phx.topology.IntegralSheafRestriction, ...]:
    return tuple(
        phx.topology.IntegralSheafRestriction(1, slot, ((value,),))
        for slot, value in enumerate(values)
    )


def test_signed_circle_order_and_original_coordinates() -> None:
    topology = _circle()
    ranks = ((1,), (1,))
    constant = phx.topology.compute_integral_sheaf_cohomology(
        topology, ranks, _scalar_restrictions(1, 1)
    )
    assert tuple(level.free_rank for level in constant.degrees) == (1, 1)
    assert all(not level.torsion_invariants for level in constant.degrees)
    assert all(level.generators[0].order is None for level in constant.degrees)
    assert phx.topology.verify_integral_sheaf_cohomology(
        topology, ranks, _scalar_restrictions(1, 1), constant
    )

    restrictions = _scalar_restrictions(1, -1)
    signed = phx.topology.compute_integral_sheaf_cohomology(topology, ranks, restrictions)
    level = signed.degree(1)
    assert signed.degree(0).coordinates == ((17, 0),)
    assert signed.degree(0).free_rank == 0
    assert level.coordinates == ((41, 0),)
    assert level.free_rank == 0
    assert level.torsion_invariants == (2,)
    (generator,) = level.generators
    (z,) = generator.representative
    assert generator.order == 2
    assert generator.coboundary_preimage is not None
    (b,) = generator.coboundary_preimage
    # Independent oracle: im d^0 = (-1 * 1 + 1 * -1) Z = 2 Z.
    differential = -2
    assert z % differential != 0
    assert 2 * z == differential * b
    assert phx.topology.verify_integral_sheaf_cohomology(
        topology, ranks, tuple(reversed(restrictions)), signed
    )
    # Changing both restrictions preserves the assembled map, not the source.
    assert not phx.topology.verify_integral_sheaf_cohomology(
        topology, ranks, _scalar_restrictions(2, 0), signed
    )


def _three_term_topology() -> phx.discretization.CellComplexTopology:
    vertices = phx.discretization.EntitySet("v", 0, np.asarray([10]))
    edges = phx.discretization.EntitySet("e", 1, np.asarray([21, 26, 31]))
    faces = phx.discretization.EntitySet("f", 2, np.asarray([45]))
    v_e = phx.discretization.OrientedIncidence(
        1,
        vertices,
        edges,
        phx.sparse.EdgeRelation(
            np.zeros(6, dtype=np.int32),
            np.asarray([0, 0, 1, 1, 2, 2]),
            source_size=1,
            target_size=3,
        ),
        np.asarray([-1, 1, -1, 1, -1, 1]),
    )
    e_f = phx.discretization.OrientedIncidence(
        2,
        edges,
        faces,
        phx.sparse.EdgeRelation(
            np.asarray([0, 1]), np.asarray([0, 0]), source_size=3, target_size=1
        ),
        np.asarray([1, 1]),
    )
    return phx.discretization.CellComplexTopology((vertices, edges, faces), (v_e, e_f))


def test_mixed_quotient_uses_the_outgoing_integer_kernel() -> None:
    topology = _three_term_topology()
    ranks = ((1,), (1, 1, 1), (1,))
    restrictions = _scalar_restrictions(0, 2, 0, -2, 0, 0) + tuple(
        phx.topology.IntegralSheafRestriction(2, slot, ((1,),)) for slot in range(2)
    )
    result = phx.topology.compute_integral_sheaf_cohomology(topology, ranks, restrictions)
    degree = result.degree(1)
    assert degree.coordinates == ((21, 0), (26, 0), (31, 0))
    assert (degree.free_rank, degree.torsion_invariants) == (1, (2,))
    free, torsion = degree.generators
    assert free.order is None and free.coboundary_preimage is None
    x, y, z = free.representative
    assert x + y == 0 and abs(z) == 1
    x, y, z = torsion.representative
    assert x + y == 0 and z == 0 and x % 2 == 1
    assert torsion.coboundary_preimage is not None
    (b,) = torsion.coboundary_preimage
    assert (2 * x, 2 * y, 2 * z) == (2 * b, -2 * b, 0)
    assert phx.topology.verify_integral_sheaf_cohomology(
        topology, ranks, restrictions, result
    )
    bad = restrictions[:-1] + (phx.topology.IntegralSheafRestriction(2, 1, ((2,),)),)
    with pytest.raises(ValueError, match="Nonzero consecutive integer differential"):
        phx.topology.compute_integral_sheaf_cohomology(topology, ranks, bad)
    assert not phx.topology.verify_integral_sheaf_cohomology(topology, ranks, bad, result)


def test_orientation_and_unimodular_stalk_basis_change() -> None:
    ranks = ((2,), (2,))
    original = _circle()
    original_maps = (
        phx.topology.IntegralSheafRestriction(1, 0, ((1, 0), (0, 1))),
        phx.topology.IntegralSheafRestriction(1, 1, ((-1, 0), (0, 1))),
    )
    changed = _circle(reverse=True)
    # Left-multiply both transports by T^-1 = ((1, 0), (-1, 1)).
    changed_maps = (
        phx.topology.IntegralSheafRestriction(1, 0, ((1, 0), (-1, 1))),
        phx.topology.IntegralSheafRestriction(1, 1, ((-1, 0), (1, 1))),
    )
    a = phx.topology.compute_integral_sheaf_cohomology(original, ranks, original_maps)
    b = phx.topology.compute_integral_sheaf_cohomology(changed, ranks, changed_maps)
    for result in (a, b):
        assert result.degree(0).free_rank == 1
        assert (result.degree(1).free_rank, result.degree(1).torsion_invariants) == (
            1,
            (2,),
        )
    assert phx.topology.verify_integral_sheaf_cohomology(
        original, ranks, original_maps, a
    )
    assert phx.topology.verify_integral_sheaf_cohomology(changed, ranks, changed_maps, b)
    assert not phx.topology.verify_integral_sheaf_cohomology(
        changed, ranks, changed_maps, a
    )
    old_z = a.degree(1).generators[1].representative
    x, y = b.degree(1).generators[1].representative
    # Compare classes after transporting by T and the edge orientation reversal.
    assert old_z[1] + x + y == 0
    assert (old_z[0] + x) % 2 == 0


def test_inactive_routes_and_cells_are_not_coordinates() -> None:
    topology = _circle(inactive=True)
    ranks = ((1, 50), (1,))
    restrictions = _scalar_restrictions(1, -1)
    result = phx.topology.compute_integral_sheaf_cohomology(topology, ranks, restrictions)
    assert result.degree(0).coordinates == ((17, 0),)
    assert result.degree(1).torsion_invariants == (2,)
    for slot in (2, 3):
        extra = phx.topology.IntegralSheafRestriction(1, slot, ((1,),))
        with pytest.raises(ValueError, match="only active occurrences"):
            phx.topology.compute_integral_sheaf_cohomology(
                topology, ranks, (*restrictions, extra)
            )


def test_large_coefficients_and_same_id_tampering() -> None:
    topology = _circle()
    ranks = ((1,), (1,))
    large = 1 << 15_000  # Beyond int64 and Python's usual decimal-string limit.
    restrictions = _scalar_restrictions(0, large)
    result = phx.topology.compute_integral_sheaf_cohomology(topology, ranks, restrictions)
    degree = result.degree(1)
    assert degree.torsion_invariants == (large,)
    assert phx.topology.verify_integral_sheaf_cohomology(
        topology, ranks, restrictions, result
    )
    (generator,) = degree.generators
    oversized_multiple = replace(
        generator,
        order=2 * large,
        coboundary_preimage=tuple(
            2 * value for value in generator.coboundary_preimage or ()
        ),
    )
    # The forged multiple is a genuine coboundary but is not the exact order.
    tampered = replace(
        degree, torsion_invariants=(2 * large,), generators=(oversized_multiple,)
    )
    fake_degrees = (result.degree(0), tampered)
    changed = replace(
        result,
        degrees=fake_degrees,
        result_id=_result_id(result.source_id, result.evidence, fake_degrees),
    )
    assert not phx.topology.verify_integral_sheaf_cohomology(
        topology, ranks, restrictions, changed
    )


@pytest.mark.parametrize(
    ("policy", "error"),
    (
        (
            phx.topology.TopologyResourcePolicy(max_reduction_entries=11),
            "max_reduction_entries",
        ),
        (phx.topology.TopologyResourcePolicy(max_operations=1), "max_operations"),
        (
            phx.topology.TopologyResourcePolicy(max_rational_bit_length=4),
            "max_rational_bit_length",
        ),
        (
            phx.topology.TopologyResourcePolicy(max_representative_entries=1),
            "max_representative_entries",
        ),
        (
            phx.topology.TopologyResourcePolicy(max_boundary_nonzeros=1),
            "max_boundary_nonzeros",
        ),
    ),
)
def test_resource_refusal_is_not_a_claim(
    policy: phx.topology.TopologyResourcePolicy, error: str
) -> None:
    topology = _circle()
    ranks = ((1,), (1,))
    restrictions = _scalar_restrictions(-8, 8)  # Individually four bits; sum is five.
    result = phx.topology.compute_integral_sheaf_cohomology(topology, ranks, restrictions)
    for operation in (
        lambda: phx.topology.compute_integral_sheaf_cohomology(
            topology, ranks, restrictions, resources=policy
        ),
        lambda: phx.topology.verify_integral_sheaf_cohomology(
            topology, ranks, restrictions, result, resources=policy
        ),
    ):
        with pytest.raises(phx.topology.TopologyResourceError, match=error):
            operation()


def test_empty_differential_preflights_dense_transforms() -> None:
    point = phx.discretization.EntitySet("point", 0, np.asarray([11]))
    topology = phx.discretization.CellComplexTopology((point,), ())
    with pytest.raises(phx.topology.TopologyResourceError, match="max_reduction_entries"):
        phx.topology.compute_integral_sheaf_cohomology(
            topology,
            ((64,),),
            (),
            resources=phx.topology.TopologyResourcePolicy(max_reduction_entries=16),
        )


def test_zero_rank_and_restriction_shape_contract() -> None:
    topology = _circle()
    ranks = (np.asarray([2]), np.asarray([0]))
    maps = (
        phx.topology.IntegralSheafRestriction(1, 0, ()),
        phx.topology.IntegralSheafRestriction(1, 1, np.empty((0, 2), dtype=object)),
    )
    result = phx.topology.compute_integral_sheaf_cohomology(topology, ranks, maps)
    assert tuple(value.free_rank for value in result.degrees) == (2, 0)
    assert phx.topology.verify_integral_sheaf_cohomology(topology, ranks, maps, result)
    with pytest.raises(ValueError, match="exactly one restriction"):
        phx.topology.compute_integral_sheaf_cohomology(
            topology, ranks, (maps[0], maps[0])
        )
    wrong = phx.topology.IntegralSheafRestriction(1, 1, np.empty((0, 1), dtype=object))
    with pytest.raises(ValueError, match="incompatible stalk dimensions"):
        phx.topology.compute_integral_sheaf_cohomology(topology, ranks, (maps[0], wrong))
    with pytest.raises(TypeError, match="integer"):
        phx.topology.IntegralSheafRestriction(1, 0, np.asarray([[1.0]]))
