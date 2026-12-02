#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.equations.fem._embedded_coupling import (
    ConservativeOversetPlan,
    CutCellConservationPlan,
    OversetConnectivity,
    SlidingMortarPlan,
)
from phydrax.equations.fem._moving_conservation import MovingTraceRoute
from phydrax.equations.fem._trace_routes import PreparedDGTraceRoute


def test_overset_transfer_preserves_constants_and_accounts_content() -> None:
    connectivity = OversetConnectivity(
        jnp.asarray(((0, 1), (1, 2))),
        jnp.asarray((3, 4)),
        jnp.asarray(((0.25, 0.75), (0.5, 0.5))),
        jnp.asarray(((0.2, 0.3), (0.1, 0.4))),
        jnp.asarray((0.5, 0.5)),
        jnp.asarray((True, True)),
    )
    plan = ConservativeOversetPlan(connectivity)
    constant = jnp.ones((5, 2))
    constant_result = plan.transfer(constant)
    np.testing.assert_allclose(constant_result.receptor_state, 1.0)
    assert constant_result.successful
    state = jnp.asarray(((1.0,), (2.0,), (4.0,), (0.0,), (0.0,)))
    result = plan.transfer(state)
    assert result.conservation_defect <= 1.0e-12
    np.testing.assert_allclose(
        jnp.sum(result.donor_content_correction, axis=0),
        jnp.sum(
            jnp.asarray(((0.2, 0.3), (0.1, 0.4)))
            * state[jnp.asarray(((0, 1), (1, 2)))][..., 0],
            axis=(0, 1),
        )
        - jnp.sum(result.receptor_content),
        atol=3.0e-12,
    )


def test_cut_cell_merge_and_sliding_mortar_are_exactly_conservative() -> None:
    cut = CutCellConservationPlan(
        jnp.asarray((0.02, 0.8, 1.0)),
        jnp.ones((3, 2)),
        jnp.asarray((1, -1, -1)),
    )
    contents = jnp.asarray(((1.0,), (2.0,), (3.0,)))
    merged = cut.merge_small_cell_contents(contents)
    np.testing.assert_allclose(jnp.sum(merged), jnp.sum(contents))
    np.testing.assert_allclose(merged[:, 0], (0.0, 3.0, 3.0))

    current = PreparedDGTraceRoute(
        "conforming",
        jnp.asarray((0,)),
        neighbor_dofs=jnp.asarray((1,)),
        owner_basis=jnp.asarray(((1.0,),)),
        neighbor_basis=jnp.asarray(((1.0,),)),
        physical_points=jnp.asarray(((0.0, 0.0),)),
        physical_weights=jnp.asarray((1.0,)),
        normal=jnp.asarray(((1.0, 0.0),)),
        route_id="current",
    )
    next_route = PreparedDGTraceRoute(
        "conforming",
        jnp.asarray((0,)),
        neighbor_dofs=jnp.asarray((1,)),
        owner_basis=jnp.asarray(((1.0,),)),
        neighbor_basis=jnp.asarray(((1.0,),)),
        physical_points=jnp.asarray(((0.1, 0.0),)),
        physical_weights=jnp.asarray((1.2,)),
        normal=jnp.asarray(((1.0, 0.0),)),
        route_id="next",
    )
    sliding = SlidingMortarPlan(
        (MovingTraceRoute(current, next_route),), jnp.asarray((0.75,))
    )
    owner, neighbor = sliding.flux_contributions(0.5, (jnp.asarray(((2.0,),)),))[0]
    np.testing.assert_allclose(owner + neighbor, 0.0, atol=2.0e-12)


def test_cut_cell_threshold_and_chain_destination_own_the_conservative_action() -> None:
    volumes = jnp.asarray([0.12, 0.48, 0.02, 0.90])
    faces = jnp.ones((4, 2))
    targets = jnp.asarray([1, -1, 0, -1])
    plan = CutCellConservationPlan(volumes, faces, targets, minimum_volume_fraction=0.15)
    stricter = CutCellConservationPlan(
        volumes, faces, targets, minimum_volume_fraction=0.01
    )
    assert plan.plan_id != stricter.plan_id
    contents = jnp.arange(8.0, dtype=jnp.float64).reshape(4, 2)
    result, back = jax.vjp(plan.merge_small_cell_contents, contents)
    np.testing.assert_array_equal(
        result, [[0.0, 0.0], [6.0, 9.0], [0.0, 0.0], [6.0, 7.0]]
    )
    np.testing.assert_array_equal(stricter.merge_small_cell_contents(contents), contents)
    dual = jnp.arange(4.0, dtype=jnp.float64)[:, None] * jnp.ones((1, 2))
    np.testing.assert_array_equal(back(dual)[0], dual[jnp.asarray([1, 1, 1, 3])])


@pytest.mark.parametrize(
    "fractions,targets,reason",
    [
        ((0.02, 1.0), (0, -1), "cycle"),
        ((0.02, 0.01), (1, 0), "cycle"),
        ((0.02, 0.0), (1, -1), "active"),
        ((float("nan"), 1.0), (1, -1), "fractions"),
        ((0.02, 1.0), (2**32, -1), "int32"),
    ],
    ids=[
        "self-merge",
        "cyclic-chain",
        "inactive-target",
        "nonfinite-cell",
        "narrowing-alias",
    ],
)
def test_cut_cell_plan_refuses_nonconservative_routes(
    fractions: tuple[float, float], targets: tuple[int, int], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        CutCellConservationPlan(
            np.asarray(fractions), np.ones((2, 2)), np.asarray(targets, dtype=np.int64)
        )
