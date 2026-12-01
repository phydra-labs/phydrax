#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Quasi-static 6-DOF bond-stress collapse and momentum-conserving island splitting.

Authors a Voronoi-fragmented concrete column anchored to the ground plane,
evaluates 6-DOF quasi-static bond stresses under self-weight and lateral load,
fractures overloaded bonds, splits disconnected rigid islands through the
hierarchical support graph, and commits the resulting island split into a
preallocated rigid-body topology pool with exact mass and momentum conservation
evidence.
"""

from __future__ import annotations

import json
import math

import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.discretization.particle import (
    author_voronoi_fracture,
    BondStressGraphPlan,
    BondStressMaterialPlan,
    BondStressSolverPolicy,
    box_convex_shape,
    commit_island_split_to_topology_pool,
    initialize_topology_event_record,
    solve_bond_stress,
    split_support_graph_islands,
    TopologyEventPlan,
    TopologyPoolState,
    VoronoiFractureAuthoringPlan,
)


def _parallel_axis_inertia(
    masses: Array,
    local_offsets: Array,
    inertias: Array,
    /,
) -> Array:
    eye3 = jnp.eye(3, dtype=masses.dtype)[None, :, :]
    r_sq = jnp.sum(local_offsets * local_offsets, axis=-1)
    outer = local_offsets[:, :, None] * local_offsets[:, None, :]
    shifted = inertias + masses[:, None, None] * (r_sq[:, None, None] * eye3 - outer)
    return jnp.sum(shifted, axis=0)


def main() -> None:
    column_shell = box_convex_shape([0.0, 0.0, 0.0], [0.8, 0.8, 2.4])
    authoring_plan = VoronoiFractureAuthoringPlan(
        column_shell,
        8,
        pattern="uniform",
        seed=17,
        density=2400.0,
        ground_plane_z=0.0,
    )
    authored = author_voronoi_fracture(authoring_plan)

    fixed_mask = authored.support_hierarchy_plan.world_bonded_mask
    _, _, kinematics, prepared_bonds, prepared_support = (
        authored.prepare_rigid_body_system(fixed_mask=fixed_mask)
    )

    material = BondStressMaterialPlan(
        compression_elastic_limit=2.5e5,
        compression_fatal_limit=5.0e5,
        tension_elastic_limit=2.0e4,
        tension_fatal_limit=4.0e4,
        shear_elastic_limit=2.5e4,
        shear_fatal_limit=5.0e4,
    )
    policy = BondStressSolverPolicy(
        tolerance=1.0e-8,
        max_iterations=256,
        linear_solver="lsmr",
    )
    prepared_stress = BondStressGraphPlan(
        authored.bond_graph_plan,
        material,
        policy=policy,
        node_volumes=authored.chunk_volumes,
    ).prepare(prepared_bonds)

    # Apply self-weight plus a lateral overturning impact on upper column chunks.
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)
    upper_chunks = authored.chunk_centroids[:, 2] > jnp.asarray(1.2, dtype=jnp.float64)
    lateral_load = jnp.zeros((authored.chunk_count, 3), dtype=jnp.float64)
    lateral_load = lateral_load.at[:, 0].set(
        jnp.where(
            upper_chunks,
            jnp.asarray(4.0e3, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
    )
    stress = solve_bond_stress(
        prepared_stress,
        kinematics,
        gravity=gravity,
        external_force=lateral_load,
    )
    if not bool(stress.successful):
        raise RuntimeError(
            "Quasi-static bond stress solve failed: "
            f"status={int(stress.solve_status)}, iterations={int(stress.iterations)}."
        )

    intact_after = stress.bond_state.intact
    broken_count = int(jnp.sum(~intact_after))
    if broken_count == 0:
        raise RuntimeError("Expected lateral impact load to fracture at least one bond.")

    support_state = prepared_support.initialize_state()
    split_res = split_support_graph_islands(prepared_support, support_state, intact_after)
    if not bool(split_res.successful):
        raise RuntimeError(
            "Support-graph island split failed: "
            f"overflow={bool(split_res.island_overflow)}."
        )

    # Commit the fractured column split into a preallocated rigid-body topology pool
    # to certify exact mass, linear-momentum, and angular-momentum conservation.
    chunk_masses = authored.chunk_masses.astype(jnp.float64)
    total_mass = jnp.sum(chunk_masses)
    parent_com = (
        jnp.sum(chunk_masses[:, None] * authored.chunk_centroids, axis=0) / total_mass
    )
    local_offsets = authored.chunk_centroids - parent_com[None, :]
    parent_inertia = _parallel_axis_inertia(
        chunk_masses, local_offsets, authored.chunk_inertia_com
    )

    island_count = int(split_res.island_count)
    owner_capacity = max(island_count + 2, 4)
    topology_plan = TopologyEventPlan(
        owner_capacity,
        max(island_count, 2),
        2,
        3,
    )
    angle = math.pi / 12.0
    quat = jnp.asarray(
        [math.cos(0.5 * angle), 0.0, math.sin(0.5 * angle), 0.0], dtype=jnp.float64
    )
    active_init = jnp.zeros((owner_capacity,), dtype=jnp.bool_).at[0].set(True)
    pool_state = TopologyPoolState(
        stable_ids=jnp.arange(1, owner_capacity + 1, dtype=jnp.int64),
        active=active_init,
        parent_ids=-jnp.ones((owner_capacity,), dtype=jnp.int64),
        position=jnp.zeros((owner_capacity, 3), dtype=jnp.float64).at[0].set(parent_com),
        velocity=jnp.zeros((owner_capacity, 3), dtype=jnp.float64)
        .at[0]
        .set(jnp.asarray([0.35, -0.1, -0.2], dtype=jnp.float64)),
        orientation=jnp.broadcast_to(quat[None, :], (owner_capacity, 4)),
        angular_velocity=jnp.zeros((owner_capacity, 3), dtype=jnp.float64)
        .at[0]
        .set(jnp.asarray([0.0, 0.25, 0.1], dtype=jnp.float64)),
        mass=jnp.zeros((owner_capacity,), dtype=jnp.float64).at[0].set(total_mass),
        inertia_body=jnp.broadcast_to(
            jnp.eye(3, dtype=jnp.float64)[None, :, :], (owner_capacity, 3, 3)
        )
        .at[0]
        .set(parent_inertia),
        next_event_id=jnp.asarray(0, dtype=jnp.int64),
    )
    event_record = initialize_topology_event_record(topology_plan, np.float64)

    topo_split = commit_island_split_to_topology_pool(
        topology_plan,
        pool_state,
        event_record,
        jnp.asarray(0, dtype=jnp.int32),
        split_res.island_ids,
        jnp.ones((authored.chunk_count,), dtype=jnp.bool_),
        chunk_masses,
        local_offsets,
        authored.chunk_inertia_com,
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    if island_count >= 2 and not bool(topo_split.successful):
        raise RuntimeError("Topology pool island-split commit failed conservation check.")

    summary = {
        "authoring": {
            "chunk_count": authored.chunk_count,
            "bond_count": authored.bond_count,
            "shell_volume_m3": float(authored.shell_volume),
            "volume_residual_m3": float(authored.volume_residual),
        },
        "bond_stress": {
            "iterations": int(stress.iterations),
            "max_tension_stress_pa": float(jnp.max(stress.tension_stress)),
            "max_shear_stress_pa": float(jnp.max(stress.shear_stress)),
            "max_compression_stress_pa": float(jnp.max(stress.compression_stress)),
            "broken_bonds": broken_count,
            "intact_bonds": int(jnp.sum(intact_after)),
        },
        "support_graph": {
            "initial_islands": int(support_state.island_count),
            "post_fracture_islands": island_count,
            "did_split": bool(split_res.did_split),
            "world_supported_chunks": int(jnp.sum(split_res.world_supported_mask)),
            "detached_chunks": int(jnp.sum(~split_res.world_supported_mask)),
            "visible_lod_chunks": int(jnp.sum(split_res.visible_chunk_mask)),
        },
        "topology_conservation": {
            "commit_successful": bool(topo_split.successful),
            "mass_residual_kg": abs(
                float(topo_split.accepted_event_record.mass_residual[0])
            ),
            "linear_momentum_residual": float(
                jnp.linalg.norm(
                    topo_split.accepted_event_record.linear_momentum_residual[0]
                )
            ),
            "angular_momentum_residual": float(
                jnp.linalg.norm(
                    topo_split.accepted_event_record.angular_momentum_residual[0]
                )
            ),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
