#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Coupled sparse-block buoyant plume, particle isosurface meshing, and NanoVDB export.

Builds a 3D halo-padded sparse block topology, advances a reduced-order
phenomenological buoyant combustion plume coupled with MacCormack advection,
vorticity confinement, and sparse multigrid Poisson projection, then extracts a
smoothed surface mesh from an ellipsoidal particle cloud via Yu-Turk anisotropy
and sparse marching cubes, and encodes sparse fields into verified NanoVDB
binary buffers.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.finite_volume import (
    PhenomenologicalPlumeCombustionPlan,
    PlumeCombustionState,
    SparseMACAdvectionPlan,
    SparseMultigridPoissonPlan,
    SparseVorticityConfinementPlan,
)
from phydrax.discretization.particle import (
    SparseIsosurfaceExtractionPlan,
    YuTurkAnisotropyPlan,
)
from phydrax.discretization.spatial import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
)
from phydrax.interchange import (
    decode_nanovdb_header,
    encode_nanovdb_bytes,
    NanoVDBExportPolicy,
)


def _build_sparse_domain(
    *,
    grid_n: int = 8,
    block_n: int = 4,
) -> tuple[HaloSparseBlockTopologyPlan, HaloSparseBlockTopologyState]:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(grid_n, periodic=False),
            UniformCellAxisSpec(grid_n, periodic=False),
            UniformCellAxisSpec(grid_n, periodic=False),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    )
    blocks_per_axis = grid_n // block_n
    active_blocks = jnp.asarray(
        [
            [x, y, z]
            for x in range(blocks_per_axis)
            for y in range(blocks_per_axis)
            for z in range(blocks_per_axis)
        ],
        dtype=jnp.int32,
    )
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        active_blocks.shape[0],
        layout=index_space.primary_entity_layout,
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan,
        halo_width=1,
        default_boundary_mode="ambient",
    )
    state = halo_plan.build_from_block_coordinates(active_blocks)
    return halo_plan, state


def _run_coupled_plume(
    halo_plan: HaloSparseBlockTopologyPlan,
    topology: HaloSparseBlockTopologyState,
    *,
    num_steps: int = 3,
    dt: float = 0.02,
) -> tuple[PlumeCombustionState, list[dict[str, float]]]:
    plume_plan = PhenomenologicalPlumeCombustionPlan(
        halo_plan,
        ambient_temperature=300.0,
        ignition_temperature=450.0,
        burn_rate=5.0,
        heat_release_per_fuel=900.0,
        smoke_yield_per_fuel=0.6,
        thermal_buoyancy=0.03,
        smoke_weight=0.2,
        expansion_coefficient=2.0,
    )
    advection = SparseMACAdvectionPlan(
        halo_plan, scheme="maccormack", sampling_mode="halo-local"
    ).prepare()
    vorticity = SparseVorticityConfinementPlan(halo_plan, confinement_strength=0.15)
    poisson = SparseMultigridPoissonPlan(
        halo_plan,
        boundary_mode="ambient",
        max_levels=2,
        cycles=10,
        pre_smoothing=1,
        post_smoothing=1,
        relative_tolerance=1.0e-5,
    ).prepare(topology)

    xyz = topology.voxel_coordinates(dtype=jnp.float64)
    r2 = (xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.4) ** 2 + (xyz[..., 2] - 0.5) ** 2
    pocket = r2 < 0.24**2

    plume_state = PlumeCombustionState(
        temperature=jnp.where(
            pocket,
            jnp.asarray(720.0, dtype=jnp.float64),
            jnp.asarray(300.0, dtype=jnp.float64),
        ),
        fuel=jnp.where(
            pocket,
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        ),
        burn=halo_plan.allocate_interior(dtype=jnp.float64),
        smoke=halo_plan.allocate_interior(dtype=jnp.float64),
    )
    velocity = halo_plan.allocate_interior(trailing_shape=(3,), dtype=jnp.float64)
    step_dt = jnp.asarray(dt, dtype=jnp.float64)

    step_fn = jax.jit(
        lambda state_p, vel_u: plume_plan.advance_coupled_step(
            topology,
            state_p,
            vel_u,
            advection,
            poisson,
            step_dt,
            vorticity_plan=vorticity,
        )
    )

    history: list[dict[str, float]] = []
    for step_idx in range(num_steps):
        plume_res, poisson_res = step_fn(plume_state, velocity)
        if not bool(plume_res.successful):
            raise RuntimeError(f"Plume combustion step {step_idx} failed.")
        if not bool(poisson_res.successful) or not bool(poisson_res.converged):
            raise RuntimeError(
                f"Sparse multigrid Poisson projection failed at step {step_idx}: "
                f"residual={float(poisson_res.poisson_residual_l2):.3e}."
            )
        plume_state = plume_res.state
        velocity = poisson_res.projected_velocity
        history.append(
            {
                "step": float(step_idx + 1),
                "fuel_burned": float(plume_res.total_fuel_burned),
                "peak_temperature_k": float(plume_res.peak_temperature),
                "max_smoke": float(jnp.max(plume_state.smoke)),
                "max_upward_velocity": float(jnp.max(velocity[..., 1])),
                "poisson_residual_l2": float(poisson_res.poisson_residual_l2),
            }
        )
    return plume_state, history


def _make_droplet_particles() -> Array:
    xs = np.linspace(0.32, 0.68, 4, dtype=np.float64)
    ys = np.linspace(0.38, 0.62, 3, dtype=np.float64)
    zs = np.linspace(0.32, 0.68, 4, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)
    rel = (pts - np.asarray((0.5, 0.5, 0.5), dtype=np.float64)) / np.asarray(
        (0.22, 0.16, 0.22), dtype=np.float64
    )
    inside = np.sum(rel * rel, axis=-1) <= 1.05
    return jnp.asarray(pts[inside], dtype=jnp.float64)


def main() -> None:
    halo_plan, topology = _build_sparse_domain(grid_n=8, block_n=4)
    plume_state, plume_history = _run_coupled_plume(halo_plan, topology, num_steps=3)

    particles = _make_droplet_particles()
    aniso_plan = YuTurkAnisotropyPlan(
        0.18,
        position_smoothing_lambda=0.8,
        minimum_neighbors=6,
        k_min=0.35,
        k_max=1.8,
        maximum_anisotropy=3.5,
    )
    anisotropy = aniso_plan.evaluate(particles)
    if not bool(anisotropy.successful):
        raise RuntimeError("Yu-Turk anisotropy evaluation failed.")

    iso_plan = SparseIsosurfaceExtractionPlan(
        halo_plan,
        algorithm="marching-cubes",
        filter_ops=("gaussian-smooth",),
        vertex_capacity=1024,
        triangle_capacity=2048,
        particle_radius=0.13,
        smoothing_iterations=2,
    )
    prepared_iso = iso_plan.prepare()
    mesh, sdf_field = prepared_iso.extract_from_particles(
        topology, particles, anisotropy=anisotropy
    )
    if not bool(mesh.successful) or int(mesh.triangle_count) == 0:
        raise RuntimeError(
            "Sparse isosurface extraction failed: "
            f"vertex_overflow={bool(mesh.vertex_overflow)}, "
            f"triangle_overflow={bool(mesh.triangle_overflow)}, "
            f"triangles={int(mesh.triangle_count)}."
        )

    smoke_nvdb = encode_nanovdb_bytes(
        topology,
        values=plume_state.smoke,
        name="plume_smoke",
        policy=NanoVDBExportPolicy(
            grid_type="float32",
            grid_class="fog-volume",
            prune_leaves=True,
            prune_tolerance=1.0e-5,
            checksum_mode="full",
        ),
    )
    smoke_header = decode_nanovdb_header(smoke_nvdb)

    sdf_nvdb = encode_nanovdb_bytes(
        topology,
        values=sdf_field,
        name="droplet_sdf",
        background_value=iso_plan.narrow_band_value,
        policy=NanoVDBExportPolicy(
            grid_type="float32",
            grid_class="level-set",
            prune_leaves=True,
            prune_tolerance=1.0e-5,
            checksum_mode="full",
        ),
    )
    sdf_header = decode_nanovdb_header(sdf_nvdb)

    semi_axes = np.asarray(anisotropy.semi_axes, dtype=np.float64)
    ratios = semi_axes[:, 2] / np.maximum(semi_axes[:, 0], 1.0e-12)
    summary = {
        "active_sparse_blocks": int(jnp.sum(topology.block_active)),
        "plume_steps": plume_history,
        "isosurface": {
            "particle_count": particles.shape[0],
            "max_anisotropy_ratio": float(np.max(ratios)),
            "vertex_count": int(mesh.vertex_count),
            "triangle_count": int(mesh.triangle_count),
        },
        "nanovdb": {
            "smoke_bytes": len(smoke_nvdb),
            "smoke_active_voxels": smoke_header.voxel_count,
            "smoke_checksum_valid": smoke_header.checksum_valid,
            "sdf_bytes": len(sdf_nvdb),
            "sdf_active_voxels": sdf_header.voxel_count,
            "sdf_checksum_valid": sdf_header.checksum_valid,
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
