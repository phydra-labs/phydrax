#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import os
import subprocess
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _compiled(cells: Any = 16) -> Any:
    grid = phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(cells, periodic=True),),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]]))
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="distributed-advection",
    )
    problem = phx.equations.ConservationProblemIR(
        "distributed-advection",
        "state",
        system,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.PiecewiseConstantReconstruction(),
        phx.discretization.RusanovFluxPlan(),
    )
    return phx.equations.compile_conservation_problem(problem, discretization, method)


def test_named_sharding_plan_validates_local_extent_and_shards_state() -> None:
    plan = phx.discretization.FiniteVolumeDecompositionPlan(
        (16,), (1,), ("x",), halo_width=2
    )
    prepared = plan.prepare((jax.devices()[0],))
    state = prepared.shard_state(jnp.ones((16, 1)))

    assert prepared.local_shape == (16,)
    assert prepared.report.device_count == 1
    assert state.sharding == prepared.cell_sharding


def test_distributed_residual_matches_local_residual_on_one_device() -> None:
    compiled = _compiled()
    decomposition = phx.discretization.FiniteVolumeDecompositionPlan(
        (16,), (1,), ("x",), halo_width=1
    ).prepare((jax.devices()[0],))
    x = compiled.discretization.grid.structured_axes[0].interval_centers
    state = jnp.sin(2.0 * jnp.pi * x)[:, None]
    sharded = decomposition.shard_state(state)
    distributed = decomposition.residual(compiled.dynamics, 0.0, sharded)
    local = compiled(0.0, state)

    np.testing.assert_allclose(distributed, local, rtol=1e-12, atol=1e-12)


def test_periodic_halo_on_sharded_state_has_expected_wrapped_layers() -> None:
    decomposition = phx.discretization.FiniteVolumeDecompositionPlan(
        (8,), (1,), ("x",), halo_width=2
    ).prepare((jax.devices()[0],))
    state = decomposition.shard_state(jnp.arange(8.0)[:, None])
    halo = decomposition.periodic_halo(state, 0)

    np.testing.assert_allclose(halo[:2, 0], [6.0, 7.0])
    np.testing.assert_allclose(halo[-2:, 0], [0.0, 1.0])


def test_decomposition_rejects_nondivisible_or_halo_dominated_domains() -> None:
    with pytest.raises(ValueError, match="divide exactly"):
        phx.discretization.FiniteVolumeDecompositionPlan(
            (10,), (3,), ("x",), halo_width=1
        )
    with pytest.raises(ValueError, match="smaller"):
        phx.discretization.FiniteVolumeDecompositionPlan((8,), (4,), ("x",), halo_width=2)


@pytest.mark.skipif(
    len(jax.devices()) < 2,
    reason="requires at least two JAX devices",
)
def test_two_device_routes_and_residual_match_single_device() -> None:
    compiled = _compiled(16)
    decomposition = phx.discretization.FiniteVolumeDecompositionPlan(
        (16,), (2,), ("x",), halo_width=1
    ).prepare(jax.devices()[:2])
    x = compiled.discretization.grid.structured_axes[0].interval_centers
    state = jnp.sin(2.0 * jnp.pi * x)[:, None]
    sharded = decomposition.shard_state(state)
    distributed = decomposition.residual(compiled.dynamics, 0.0, sharded)

    assert len(decomposition.halo_routes) == 2
    assert {route.side for route in decomposition.halo_routes} == {
        "lower",
        "upper",
    }
    np.testing.assert_allclose(distributed, compiled(0.0, state), rtol=1e-12, atol=1e-12)


def test_decomposition_halo_mode_selection_and_plan_id() -> None:
    default = phx.discretization.FiniteVolumeDecompositionPlan(
        (16,), (1,), ("x",), halo_width=1
    )
    shard_map = phx.discretization.FiniteVolumeDecompositionPlan(
        (16,), (1,), ("x",), halo_width=1, halo_mode="shard-map"
    )
    gspmd = phx.discretization.FiniteVolumeDecompositionPlan(
        (16,), (1,), ("x",), halo_width=1, halo_mode="gspmd"
    )

    assert default.halo_mode == "shard-map"
    assert default.plan_id == shard_map.plan_id
    assert shard_map.plan_id != gspmd.plan_id

    with pytest.raises(ValueError, match="halo_mode"):
        phx.discretization.FiniteVolumeDecompositionPlan(
            (16,),
            (1,),
            ("x",),
            halo_width=1,
            # ty: ignore[invalid-argument-type]
            halo_mode="invalid",
        )


def _assert_multidevice_shard_map_parity() -> None:
    devices = jax.devices()
    assert len(devices) >= 4
    _assert_viscous_1d_shard_map_parity(devices)
    _assert_cartesian_and_mapped_2d_shard_map_parity(devices)
    _assert_nonuniform_and_mixed_precision_shard_map_parity(devices)
    _assert_degenerate_pole_shard_map_parity(devices)
    _assert_cellwise_les_resolves_gspmd(devices)


def _assert_viscous_1d_shard_map_parity(devices: list[jax.Device]) -> None:
    # 1D 2-device periodic and bounded MUSCL + HLLC + viscous parity
    for periodic in (True, False):
        grid_1d = phx.discretization.TensorGridPlan(
            (phx.discretization.UniformCellAxisSpec(16, periodic=periodic),),
            axis_names=("x",),
        ).prepare(jnp.asarray([[0.0], [1.0]]))
        system_1d = phx.equations.CompressibleNavierStokesSystem(
            phx.equations.ConstantTransport(0.03, 0.05), 1
        )
        disc_1d = phx.discretization.FiniteVolumePlan(
            grid_1d, component_names=system_1d.component_names
        ).prepare()
        boundaries_1d = (
            phx.discretization.FiniteVolumeBoundarySet.periodic(("x",))
            if periodic
            else phx.discretization.FiniteVolumeBoundarySet(
                ("x",),
                (
                    phx.discretization.FiniteVolumeBoundaryPair(
                        phx.discretization.NoSlipAdiabaticWallBoundary(jnp.zeros((1,))),
                        phx.discretization.ExtrapolationBoundary(),
                    ),
                ),
            )
        )
        x1 = disc_1d.cell_centers[..., 0]
        state_1d = system_1d.primitive_to_conserved(
            jnp.stack(
                (
                    1.0 + 0.1 * jnp.sin(2.0 * jnp.pi * x1),
                    0.3 + 0.05 * jnp.cos(2.0 * jnp.pi * x1),
                    1.2 + 0.08 * jnp.sin(2.0 * jnp.pi * x1),
                ),
                axis=-1,
            )
        )
        method_1d = phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.MUSCLReconstruction(
                phx.discretization.VanAlbadaLimiter(), variable_space="primitive"
            ),
            phx.discretization.HLLCFluxPlan(),
            viscous=phx.discretization.ViscousFluxPlan("diamond"),
        )
        compiled_1d = phx.equations.compile_conservation_problem(
            phx.equations.ConservationProblemIR(
                f"dist-1d-{periodic}", "state", system_1d, boundaries_1d
            ),
            disc_1d,
            method_1d,
        )
        dynamics_1d = compiled_1d.dynamics
        assert isinstance(dynamics_1d, phx.discretization.PreparedFiniteVolumeDynamics)
        decomp_1d = phx.discretization.FiniteVolumeDecompositionPlan(
            (16,),
            (2,),
            ("x",),
            halo_width=2,
            periodic=(periodic,),
            halo_mode="shard-map",
        ).prepare(devices[:2])
        sharded_1d = decomp_1d.shard_state(state_1d)
        expected_1d = compiled_1d(jnp.asarray(0.0), state_1d)
        got_1d = decomp_1d.residual(dynamics_1d, jnp.asarray(0.0), sharded_1d)
        compiled_fn_1d = decomp_1d.compile_residual(dynamics_1d, jnp.asarray(0.0))
        got_jit_1d = compiled_fn_1d(sharded_1d)
        np.testing.assert_allclose(got_1d, expected_1d, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(got_jit_1d, expected_1d, rtol=1e-11, atol=1e-11)


def _assert_cartesian_and_mapped_2d_shard_map_parity(devices: list[jax.Device]) -> None:
    # 2D 4-device (2x2) periodic + all 3 viscous schemes + gspmd parity
    grid_2d = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(8, periodic=True),
            phx.discretization.UniformCellAxisSpec(8, periodic=True),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    system_2d = phx.equations.CompressibleNavierStokesSystem(
        phx.equations.ConstantTransport(0.04, 0.06), 2
    )
    disc_2d = phx.discretization.FiniteVolumePlan(
        grid_2d, component_names=system_2d.component_names
    ).prepare()
    x2 = disc_2d.cell_centers[..., 0]
    y2 = disc_2d.cell_centers[..., 1]
    state_2d = system_2d.primitive_to_conserved(
        jnp.stack(
            (
                1.0 + 0.08 * jnp.sin(2.0 * jnp.pi * x2) * jnp.cos(2.0 * jnp.pi * y2),
                0.35 + 0.05 * jnp.sin(2.0 * jnp.pi * y2),
                -0.2 + 0.06 * jnp.cos(2.0 * jnp.pi * x2),
                1.3 + 0.07 * jnp.sin(2.0 * jnp.pi * (x2 + y2)),
            ),
            axis=-1,
        )
    )
    schemes: tuple[phx.discretization.ViscousGradientScheme, ...] = (
        "cell-averaged",
        "diamond",
        "thin-layer",
    )
    decomp_2d = phx.discretization.FiniteVolumeDecompositionPlan(
        (8, 8), (2, 2), ("x", "y"), halo_width=2, halo_mode="shard-map"
    ).prepare(devices[:4])
    decomp_2d_gspmd = phx.discretization.FiniteVolumeDecompositionPlan(
        (8, 8), (2, 2), ("x", "y"), halo_width=2, halo_mode="gspmd"
    ).prepare(devices[:4])
    sharded_2d = decomp_2d.shard_state(state_2d)
    for scheme in schemes:
        method_2d = phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.MUSCLReconstruction(
                phx.discretization.SmoothVanAlbadaLimiter()
            ),
            phx.discretization.HLLCFluxPlan(),
            viscous=phx.discretization.ViscousFluxPlan(scheme),
        )
        compiled_2d = phx.equations.compile_conservation_problem(
            phx.equations.ConservationProblemIR(
                f"dist-2d-{scheme}",
                "state",
                system_2d,
                phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y")),
            ),
            disc_2d,
            method_2d,
        )
        dynamics_2d = compiled_2d.dynamics
        assert isinstance(dynamics_2d, phx.discretization.PreparedFiniteVolumeDynamics)
        expected_2d = compiled_2d(jnp.asarray(0.0), state_2d)
        got_2d = decomp_2d.residual(dynamics_2d, jnp.asarray(0.0), sharded_2d)
        got_gspmd = decomp_2d_gspmd.residual(
            dynamics_2d,
            jnp.asarray(0.0),
            decomp_2d_gspmd.shard_state(state_2d),
        )
        np.testing.assert_allclose(got_2d, expected_2d, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(got_gspmd, expected_2d, rtol=1e-11, atol=1e-11)

    # BUG-6: cell-shaped transport_args inside SpalartAllmarasArguments and cell-shaped system leaves route to gspmd
    sa_cell_args = phx.equations.SpalartAllmarasArguments(
        jnp.ones((8, 8)), {"cell_field": jnp.ones((8, 8))}
    )
    assert decomp_2d.resolved_halo_mode(dynamics_2d, sa_cell_args) == "gspmd"
    sa_scalar_args = phx.equations.SpalartAllmarasArguments(jnp.ones((8, 8)), None)
    assert decomp_2d.resolved_halo_mode(dynamics_2d, sa_scalar_args) == "shard-map"

    # 2D 4-device (2x2) bounded warped mapped mesh + wall boundary + Roe + diamond viscous
    grid_mapped = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(8, periodic=False),
            phx.discretization.UniformCellAxisSpec(8, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    ref_mapped = phx.discretization.FiniteVolumePlan(
        grid_mapped, component_names=system_2d.component_names
    ).prepare()

    def warp(point: jax.Array) -> jax.Array:
        return jnp.stack(
            (
                point[0] + 0.07 * jnp.sin(jnp.pi * point[1]),
                point[1] + 0.05 * jnp.sin(jnp.pi * point[0]),
            ),
            axis=-1,
        )

    mapped_2d = phx.discretization.MappedFiniteVolumePlan(
        ref_mapped, warp, mapping_id="dist-mapped-2d"
    ).prepare()
    boundaries_mapped = phx.discretization.FiniteVolumeBoundarySet(
        ("x", "y"),
        (
            phx.discretization.FiniteVolumeBoundaryPair(
                phx.discretization.ExtrapolationBoundary(),
                phx.discretization.ExtrapolationBoundary(),
            ),
            phx.discretization.FiniteVolumeBoundaryPair(
                phx.discretization.NoSlipAdiabaticWallBoundary(jnp.zeros((2,))),
                phx.discretization.ExtrapolationBoundary(),
            ),
        ),
    )
    method_mapped = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.KappaReconstruction(1.0 / 3.0),
        phx.discretization.RoeFluxPlan(),
        viscous=phx.discretization.ViscousFluxPlan("diamond"),
    )
    compiled_mapped = phx.equations.compile_conservation_problem(
        phx.equations.ConservationProblemIR(
            "dist-2d-mapped", "state", system_2d, boundaries_mapped
        ),
        mapped_2d,
        method_mapped,
    )
    dynamics_mapped = compiled_mapped.dynamics
    assert isinstance(dynamics_mapped, phx.discretization.PreparedFiniteVolumeDynamics)
    xm = mapped_2d.cell_centers[..., 0]
    ym = mapped_2d.cell_centers[..., 1]
    state_mapped = system_2d.primitive_to_conserved(
        jnp.stack(
            (
                1.05 + 0.05 * jnp.sin(jnp.pi * xm),
                0.25 + 0.04 * ym,
                -0.15 + 0.03 * xm,
                1.25 + 0.06 * jnp.cos(jnp.pi * ym),
            ),
            axis=-1,
        )
    )
    decomp_mapped = phx.discretization.FiniteVolumeDecompositionPlan(
        (8, 8),
        (2, 2),
        ("x", "y"),
        halo_width=2,
        periodic=(False, False),
        halo_mode="shard-map",
    ).prepare(devices[:4])
    expected_mapped = compiled_mapped(jnp.asarray(0.0), state_mapped)
    got_mapped = decomp_mapped.residual(
        dynamics_mapped,
        jnp.asarray(0.0),
        decomp_mapped.shard_state(state_mapped),
    )
    np.testing.assert_allclose(got_mapped, expected_mapped, rtol=1e-11, atol=1e-11)


def _assert_nonuniform_and_mixed_precision_shard_map_parity(
    devices: list[jax.Device],
) -> None:
    # BUG-1: Nonuniform stretched Cartesian grid (spacing_mode="physical") conservation + parity on 2 devices
    edges_12 = jnp.asarray(
        (
            0.0,
            0.03,
            0.07,
            0.13,
            0.21,
            0.31,
            0.44,
            0.59,
            0.72,
            0.83,
            0.91,
            0.96,
            1.0,
        )
    )
    w12 = edges_12[1:] - edges_12[:-1]
    c12 = 0.5 * (edges_12[:-1] + edges_12[1:])
    nu_axis = phx.discretization.AxisDiscretization(
        nodes=c12,
        quad_weights=w12,
        basis="uniform",
        domain=phx.discretization.AxisDomain.periodic(0.0, 1.0),
        primary_entity="interval",
        lower_endpoint_included=False,
        upper_endpoint_included=False,
    )
    nu_grid = phx.discretization.PreparedTensorGrid((nu_axis,), axis_names=("x",))
    euler_1d = phx.equations.EulerSystem(1)
    nu_disc = phx.discretization.FiniteVolumePlan(
        nu_grid, component_names=euler_1d.component_names
    ).prepare()
    nu_method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.MUSCLReconstruction(
            phx.discretization.VanAlbadaLimiter(), spacing_mode="physical"
        ),
        phx.discretization.HLLCFluxPlan(),
    )
    nu_compiled = phx.equations.compile_conservation_problem(
        phx.equations.ConservationProblemIR(
            "nonuniform-physical-2dev",
            "state",
            euler_1d,
            phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
        ),
        nu_disc,
        nu_method,
    )
    nu_dyn = nu_compiled.dynamics
    assert isinstance(nu_dyn, phx.discretization.PreparedFiniteVolumeDynamics)
    nu_state = euler_1d.primitive_to_conserved(
        jnp.stack(
            (
                1.0 + 0.2 * jnp.sin(2.0 * jnp.pi * c12),
                0.5 + 0.1 * jnp.cos(2.0 * jnp.pi * c12),
                1.4 + 0.15 * jnp.sin(4.0 * jnp.pi * c12),
            ),
            axis=-1,
        )
    )
    nu_decomp = phx.discretization.FiniteVolumeDecompositionPlan(
        (12,), (2,), ("x",), halo_width=2, periodic=(True,), halo_mode="shard-map"
    ).prepare(devices[:2])
    assert nu_decomp.resolved_halo_mode(nu_dyn) == "shard-map"
    nu_expected = nu_compiled(jnp.asarray(0.0), nu_state)
    nu_got = nu_decomp.residual(nu_dyn, jnp.asarray(0.0), nu_decomp.shard_state(nu_state))
    np.testing.assert_allclose(nu_got, nu_expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        jnp.sum(nu_disc.cell_volumes[..., None] * nu_got, axis=0),
        0.0,
        atol=1e-13,
    )

    # QUALITY-3: mixed-precision (float32 storage, float64 compute) shard-map matches single-device bit-for-bit
    mixed_prec = phx.discretization.FiniteVolumePrecisionPolicy(
        jnp.float32,
        reconstruction_dtype=jnp.float64,
        flux_dtype=jnp.float64,
        reduction_dtype=jnp.float64,
    )
    mixed_dyn = phx.discretization.PreparedFiniteVolumeDynamics(
        euler_1d,
        nu_disc,
        nu_method,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
        precision=mixed_prec,
    )
    mixed_state = nu_state.astype(jnp.float32)
    mixed_expected = mixed_dyn(jnp.asarray(0.0, dtype=jnp.float32), mixed_state)
    mixed_got = nu_decomp.residual(
        mixed_dyn,
        jnp.asarray(0.0, dtype=jnp.float32),
        nu_decomp.shard_state(mixed_state),
    )
    assert mixed_got.dtype == jnp.float32
    np.testing.assert_allclose(mixed_got, mixed_expected, rtol=0.0, atol=0.0)

    # Also verify float32 reconstruction + float64 flux/reduction matches within float32 rounding tolerance
    mixed_f32_recon = phx.discretization.FiniteVolumePrecisionPolicy(
        jnp.float32,
        flux_dtype=jnp.float64,
        reduction_dtype=jnp.float64,
    )
    mixed_dyn_f32 = phx.discretization.PreparedFiniteVolumeDynamics(
        euler_1d,
        nu_disc,
        nu_method,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
        precision=mixed_f32_recon,
    )
    np.testing.assert_allclose(
        nu_decomp.residual(
            mixed_dyn_f32,
            jnp.asarray(0.0, dtype=jnp.float32),
            nu_decomp.shard_state(mixed_state),
        ),
        mixed_dyn_f32(jnp.asarray(0.0, dtype=jnp.float32), mixed_state),
        rtol=1e-4,
        atol=1e-5,
    )


def _assert_degenerate_pole_shard_map_parity(devices: list[jax.Device]) -> None:
    # BUG-3: Degenerate pole boundary on 2 devices with CharacteristicOutflowBoundary
    pole_grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("r", "theta"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 0.5 * jnp.pi]]))
    euler_2d = phx.equations.EulerSystem(2)
    pole_ref = phx.discretization.FiniteVolumePlan(
        pole_grid, component_names=euler_2d.component_names
    ).prepare()
    pole_mapped = phx.discretization.MappedFiniteVolumePlan(
        pole_ref,
        lambda point: jnp.stack(
            (point[0] * jnp.cos(point[1]), point[0] * jnp.sin(point[1]))
        ),
        mapping_id="dist-pole",
        allow_degenerate_faces=True,
    ).prepare()
    pole_bc = phx.discretization.FiniteVolumeBoundarySet(
        ("r", "theta"),
        (
            phx.discretization.FiniteVolumeBoundaryPair(
                phx.discretization.CharacteristicOutflowBoundary(
                    lambda t, p, x, n, a: 1.0, boundary_id="dist-pole-out"
                ),
                phx.discretization.ExtrapolationBoundary(),
            ),
            phx.discretization.FiniteVolumeBoundaryPair(
                phx.discretization.ExtrapolationBoundary(),
                phx.discretization.ExtrapolationBoundary(),
            ),
        ),
    )
    pole_compiled = phx.equations.compile_conservation_problem(
        phx.equations.ConservationProblemIR("dist-pole", "state", euler_2d, pole_bc),
        pole_mapped,
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.HLLCFluxPlan(),
        ),
    )
    pole_dyn = pole_compiled.dynamics
    assert isinstance(pole_dyn, phx.discretization.PreparedFiniteVolumeDynamics)
    pole_state = euler_2d.primitive_to_conserved(
        jnp.broadcast_to(jnp.asarray((1.0, 0.2, 0.1, 1.0)), pole_mapped.state_shape)
    )
    pole_decomp = phx.discretization.FiniteVolumeDecompositionPlan(
        (4, 4), (2, 1), ("r", "theta"), halo_width=1, periodic=(False, False)
    ).prepare(devices[:2])
    assert pole_decomp.resolved_halo_mode(pole_dyn) == "shard-map"
    pole_got = pole_decomp.residual(
        pole_dyn, jnp.asarray(0.0), pole_decomp.shard_state(pole_state)
    )
    np.testing.assert_allclose(
        pole_got, pole_compiled(jnp.asarray(0.0), pole_state), rtol=1e-12, atol=1e-12
    )


def _assert_cellwise_les_resolves_gspmd(devices: list[jax.Device]) -> None:
    # Cell-shaped Favre-LES filter widths inside dynamics.system route multi-device to gspmd cleanly
    r_gas = phx.equations.UNIVERSAL_GAS_CONSTANT
    les_schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("N2",),
        (phx.equations.ChemicalPhaseKind.GAS,),
        jnp.asarray((0.0289647,)),
        ("N",),
        jnp.asarray(((2,),), dtype=jnp.int32),
        jnp.asarray((0,), dtype=jnp.int32),
        gas_standard_pressure=1.0e5,
    )
    les_calorics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        les_schema,
        jnp.asarray(((2.5 * r_gas,),)),
        jnp.asarray((0.0,)),
        reference_temperature=300.0,
        minimum_temperature=100.0,
        maximum_temperature=3000.0,
    )
    les_model = phx.equations.HomogeneousHelmholtzPlan(
        phx.equations.IdealGasReferenceHelmholtzTerm(les_schema, les_calorics),
        phx.equations.ZeroResidualHelmholtzTerm(les_schema),
    )
    les_filter = phx.equations.ResolvedLESFilter(
        "dist-les-volume",
        family="implicit-grid-volume",
        axis_names=("x", "y", "z"),
        topology="tensor-product",
        boundary_class="periodic",
        scale_rule="volume-equivalent",
        commutation_status="unmodeled",
        repeated_filter_semantics="unmodeled",
    )
    les_prov = phx.equations.LESParameterProvenance(
        les_filter,
        "dist-3d-favre-les",
        "variable-density-smooth-region",
        source_kind="user",
        evidence_ids=(),
    )
    les_favre = phx.equations.PreparedFavreLESModel(
        phx.equations.SmagorinskyLESPlan(0.16).prepare(les_prov),
        phx.equations.LESFilterScale(
            jnp.broadcast_to(jnp.asarray((0.25, 0.25, 0.25)), (4, 2, 2, 3))
        ),
        phx.equations.FavreLESFieldContract(
            les_schema.schema_id, les_schema.species_names
        ),
        0.85,
        (("N2", 0.7),),
        0.5,
    )
    les_system = phx.equations.HomogeneousMixtureCompressibleNavierStokesSystem(
        les_model,
        phx.equations.ConstantTransport(1.8e-5, 0.026),
        3,
        favre_les=les_favre,
    )
    les_grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
            phx.discretization.UniformCellAxisSpec(2, periodic=True),
            phx.discretization.UniformCellAxisSpec(2, periodic=True),
        ),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.5, 0.5]]))
    les_disc = phx.discretization.FiniteVolumePlan(
        les_grid, component_names=les_system.component_names
    ).prepare()
    les_dyn = phx.discretization.PreparedFiniteVolumeDynamics(
        les_system,
        les_disc,
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.PiecewiseConstantReconstruction(),
            phx.discretization.HLLCFluxPlan(),
            viscous=phx.discretization.ViscousFluxPlan("diamond"),
        ),
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x", "y", "z")),
    )
    les_decomp = phx.discretization.FiniteVolumeDecompositionPlan(
        (4, 2, 2), (2, 1, 1), ("x", "y", "z"), halo_width=1, periodic=(True, True, True)
    ).prepare(devices[:2])
    assert les_decomp.resolved_halo_mode(les_dyn) == "gspmd"


def test_rotational_seam_and_resolved_halo_mode_parity() -> None:
    # BUG-2 & POLICY-3: 90-degree rotational MappedPeriodicSeam resolves to gspmd and matches single-device
    euler = phx.equations.EulerSystem(2)
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=True),
        ),
        axis_names=("r", "theta"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    ref = phx.discretization.FiniteVolumePlan(
        grid, component_names=euler.component_names
    ).prepare()
    rot = jnp.asarray(((0.0, -1.0), (1.0, 0.0)))
    seam = phx.discretization.MappedPeriodicSeamPlan(
        1, rot, jnp.zeros((2,)), tolerance=1e-10
    )
    mapped = phx.discretization.MappedFiniteVolumePlan(
        ref,
        lambda point: jnp.stack(
            (
                (1.0 + point[0]) * jnp.cos(0.5 * jnp.pi * point[1]),
                (1.0 + point[0]) * jnp.sin(0.5 * jnp.pi * point[1]),
            )
        ),
        mapping_id="rotational-seam-dist",
        periodic_seams=(seam,),
    ).prepare()
    pair = phx.discretization.FiniteVolumeBoundaryPair(
        phx.discretization.ExtrapolationBoundary(),
        phx.discretization.ExtrapolationBoundary(),
    )
    compiled = phx.equations.compile_conservation_problem(
        phx.equations.ConservationProblemIR(
            "rot-seam",
            "state",
            euler,
            phx.discretization.FiniteVolumeBoundarySet(("r", "theta"), (pair, None)),
        ),
        mapped,
        phx.discretization.FiniteVolumeMethodPlan(
            phx.discretization.MUSCLReconstruction(),
            phx.discretization.HLLCFluxPlan(),
        ),
    )
    dynamics = compiled.dynamics
    assert isinstance(dynamics, phx.discretization.PreparedFiniteVolumeDynamics)
    decomp = phx.discretization.FiniteVolumeDecompositionPlan(
        (4, 4),
        (1, 1),
        ("r", "theta"),
        halo_width=2,
        periodic=(False, True),
        halo_mode="shard-map",
    ).prepare((jax.devices()[0],))
    assert decomp.resolved_halo_mode(dynamics) == "gspmd"
    cx = mapped.cell_centers[..., 0]
    cy = mapped.cell_centers[..., 1]
    state = euler.primitive_to_conserved(
        jnp.stack(
            (
                1.0 + 0.05 * (cx + cy),
                0.3 + 0.04 * cx,
                -0.2 + 0.03 * cy,
                1.2 + 0.05 * cx,
            ),
            axis=-1,
        )
    )
    expected = compiled(jnp.asarray(0.0), state)
    got = decomp.residual(dynamics, jnp.asarray(0.0), decomp.shard_state(state))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(
    len(jax.devices()) < 4,
    reason="requires at least four JAX devices",
)
def test_four_device_shard_map_matches_single_device_across_schemes_and_mapped() -> None:
    _assert_multidevice_shard_map_parity()


def test_four_virtual_device_shard_map_parity_subprocess() -> None:
    env = dict(os.environ)
    existing_flags = env.get("XLA_FLAGS", "")
    flag = "--xla_force_host_platform_device_count=4"
    env["XLA_FLAGS"] = f"{existing_flags} {flag}".strip()
    script = (
        "from tests.unit.discretization.test_finite_volume_distributed import "
        "_assert_multidevice_shard_map_parity; "
        "_assert_multidevice_shard_map_parity()"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"Subprocess failed with code {completed.returncode}:\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
