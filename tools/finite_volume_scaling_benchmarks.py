#!/usr/bin/env python3
#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import get_args

import jax
import jax.numpy as jnp

import phydrax as phx


def main() -> None:
    halo_modes: tuple[phx.discretization.DistributedHaloMode, ...] = get_args(
        phx.discretization.DistributedHaloMode
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=262144)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--halo-mode",
        choices=(*halo_modes, "both"),
        default="shard-map",
    )
    arguments = parser.parse_args()
    available_devices = jax.devices()
    if (
        arguments.cells < 16
        or arguments.devices <= 0
        or arguments.devices > len(available_devices)
        or arguments.cells % arguments.devices != 0
        or arguments.repeats <= 0
    ):
        raise ValueError("Scaling benchmark controls are invalid.")
    grid = phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(arguments.cells, periodic=True),),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]], dtype=jnp.float64))
    discretization = phx.discretization.FiniteVolumePlan(grid).prepare()
    system = phx.equations.ScalarConservationSystem(
        1,
        lambda state, axis, args: state,
        lambda left, right, axis, args: jnp.ones(left.shape[:-1]),
        system_id="scaling-advection",
    )
    problem = phx.equations.ConservationProblemIR(
        "scaling-advection",
        "state",
        system,
        phx.discretization.FiniteVolumeBoundarySet.periodic(("x",)),
    )
    method = phx.discretization.FiniteVolumeMethodPlan(
        phx.discretization.MUSCLReconstruction(),
        phx.discretization.RusanovFluxPlan(),
    )
    compiled = phx.equations.compile_conservation_problem(problem, discretization, method)
    if not isinstance(compiled.dynamics, phx.discretization.PreparedFiniteVolumeDynamics):
        raise TypeError("Expected PreparedFiniteVolumeDynamics for structured scaling.")
    x = grid.structured_axes[0].interval_centers
    selected_modes: tuple[phx.discretization.DistributedHaloMode, ...] = (
        halo_modes
        if arguments.halo_mode == "both"
        else (
            phx.typing.parse(
                arguments.halo_mode,
                phx.discretization.DistributedHaloMode,
                "halo_mode",
            ),
        )
    )
    reports = []
    for mode in selected_modes:
        decomposition = phx.discretization.FiniteVolumeDecompositionPlan(
            (arguments.cells,),
            (arguments.devices,),
            ("x",),
            halo_width=2,
            halo_mode=mode,
        ).prepare(available_devices[: arguments.devices])
        state = decomposition.shard_state(jnp.sin(2.0 * jnp.pi * x)[:, None])
        action = decomposition.compile_residual(compiled.dynamics, 0.0)
        started = time.perf_counter()
        first = action(state)
        first.block_until_ready()
        compile_and_first = time.perf_counter() - started
        samples: list[float] = []
        for _ in range(arguments.repeats):
            started = time.perf_counter()
            value = action(state)
            value.block_until_ready()
            samples.append(time.perf_counter() - started)
        steady = statistics.median(samples)
        reports.append(
            {
                "cells": arguments.cells,
                "devices": arguments.devices,
                "halo_mode": mode,
                "local_cells": decomposition.local_shape[0],
                "compile_and_first_seconds": compile_and_first,
                "steady_median_seconds": steady,
                "cells_per_second": arguments.cells / steady,
                "nanoseconds_per_cell": 1e9 * steady / arguments.cells,
                "halo_width": decomposition.plan.halo_width,
                "dtype": str(state.dtype),
                "jax_version": jax.__version__,
                "backend": jax.default_backend(),
                "decomposition_id": decomposition.prepared_id,
            }
        )
    payload = reports[0] if len(reports) == 1 else {"modes": reports}
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
