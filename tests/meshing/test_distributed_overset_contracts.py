#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract tests for distributed mesh ownership, migration, restart, and overset coupling."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._execution_resources import ExecutionGroupSpec
from phydrax._execution_runtime import ExecutionGroup
from phydrax._meshcore import meshcore_available, MeshcoreUnavailableError
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    EmptyLocalCellMeshAuthority,
    PeriodicCell,
    PiecewiseConstantReconstruction,
    prepare_finite_volume_field_reconstruction,
    prepare_owner_local_finite_volume_field_reconstruction,
    UnstructuredFiniteVolumePlan,
    UnstructuredOversetPlan,
)
from phydrax.discretization._adaptive_simplex import (
    adaptive_simplex_state,
    AdaptiveSimplexLayout,
)
from phydrax.discretization._cell_complex import PolygonalConnectivity
from phydrax.discretization._cell_mesh import SimplicialConnectivity
from phydrax.discretization._exact_plc_geometry import ExactPlcCellGeometrySource
from phydrax.discretization._periodic_topology import PeriodicMeshTopology
from phydrax.discretization._view_support import OwnerLocalCellGeometry
from phydrax.discretization.fem import (
    FiniteElementDiscretization,
    FiniteElementDistributedPhasePlan,
    FiniteElementFieldSpec,
    FiniteElementHaloPlan,
    FiniteElementPlan,
    lagrange_element,
    prepare_finite_element_field_reconstruction,
)
from phydrax.geometry._overset_partition import partition_overset_triangles
from phydrax.lifecycle import (
    Composition,
    CompositionEntry,
    CompositionTransport,
)
from phydrax.meshing._assembly import MeshAssembly, MeshPart, MeshPartManifest
from phydrax.meshing._coupling import OversetCoupling
from phydrax.meshing._distribution import (
    MeshDistribution,
    MeshPartitionKind,
    MeshPartitionPolicy,
    OwnerLocalCellShardRows,
    prepare_distribution_transition,
    prepare_mesh_distribution,
    prepare_owner_local_cell_shard,
    ShardedOwnerDirectoryData,
    ShardedOwnerDirectoryWitness,
)
from phydrax.meshing._distribution_forest import (
    extract_simplex_forest,
    SimplexForestRecords,
)
from phydrax.meshing._distribution_migration import (
    accept_ownerlocal_migration,
    OwnerLocalMigrationState,
    prepare_ownerlocal_migration,
)
from phydrax.meshing._lineage import EntityLineage, EntityLineageKind, MeshLineage
from phydrax.meshing._motion import advance_owner_local_mesh_motion
from phydrax.meshing._overset import (
    OversetPartSpec,
    OversetPolicy,
    prepare_overset_connectivity,
    prepare_overset_conservative_remap,
    prepare_overset_field_transfer,
    prepare_overset_motion_rebind,
)
from phydrax.meshing._overset_exchange import _owner_local_all_gather_rows
from phydrax.meshing._overset_finite_volume import (
    _periodic_image_overlap,
    _transformed_fringe_submesh,
    prepare_owner_local_finite_volume_overset,
)
from phydrax.meshing._restart_distribution import repack_simplex_restart
from phydrax.meshing._result import CellMeshingResult
from phydrax.solver._composite_overset_poisson import solve_composite_poisson
from phydrax.solver._moving_overset_poisson import (
    _owner_local_coefficient_ids,
    _owner_local_reconstruction,
    MovingOversetPoissonPart,
    prepare_moving_overset_poisson_update,
    PreparedMovingOversetPoissonUpdate,
)


# ---------------------------------------------------------------------------
# Multi-process JAX distributed worker harness
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_multiprocess(
    tmp_path: Path,
    num_processes: int,
    worker_name: str,
    /,
    *,
    timeout: float = 120.0,
) -> list[dict[str, Any]]:
    """Run ``worker_name`` across ``num_processes`` real JAX distributed processes."""
    if os.name != "posix":
        pytest.skip(
            "Multi-process JAX CPU Gloo collectives require a POSIX host (Linux/macOS)."
        )
    port = _free_port()
    coordinator = f"127.0.0.1:{port}"
    module_path = Path(__file__).resolve()
    launcher = (
        "import importlib.util, json, os, sys\n"
        "from pathlib import Path\n"
        "import jax\n"
        "jax.distributed.initialize(\n"
        "    coordinator_address=os.environ['PHYDRAX_COORDINATOR_ADDRESS'],\n"
        "    num_processes=int(os.environ['PHYDRAX_NUM_PROCESSES']),\n"
        "    process_id=int(os.environ['PHYDRAX_PROCESS_ID']),\n"
        ")\n"
        "try:\n"
        "    spec = importlib.util.spec_from_file_location('_distributed_overset_worker', sys.argv[1])\n"
        "    assert spec is not None and spec.loader is not None\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    result = getattr(mod, sys.argv[2])()\n"
        "    Path(sys.argv[3]).write_text(json.dumps(result), encoding='utf-8')\n"
        "finally:\n"
        "    jax.distributed.shutdown()\n"
    )
    processes: list[tuple[int, subprocess.Popen[str], Path]] = []
    for rank in range(num_processes):
        out_path = tmp_path / f"{worker_name}_rank_{rank}.json"
        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        env["PHYDRAX_COORDINATOR_ADDRESS"] = coordinator
        env["PHYDRAX_NUM_PROCESSES"] = str(num_processes)
        env["PHYDRAX_PROCESS_ID"] = str(rank)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                launcher,
                str(module_path),
                worker_name,
                str(out_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        processes.append((rank, proc, out_path))
    outputs: list[dict[str, Any]] = []
    errors: list[str] = []
    for rank, proc, out_path in processes:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            errors.append(f"rank {rank} timed out:\n{stdout}\n{stderr}")
            continue
        if proc.returncode != 0:
            errors.append(
                f"rank {rank} exited with {proc.returncode}:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
            continue
        outputs.append(json.loads(out_path.read_text(encoding="utf-8")))
    if errors:
        raise AssertionError("\n\n".join(errors))
    return outputs


def _group_from_runtime(name: str, /) -> tuple[ExecutionGroup, int]:
    devices = tuple(sorted(jax.devices(), key=lambda d: d.process_index))
    ranks = tuple(d.process_index for d in devices)
    group = ExecutionGroup(
        ExecutionGroupSpec(
            name,
            ranks,
            tuple((d.process_index, d.id) for d in devices),
            mesh_axes=(("overset", len(ranks)),),
        ),
        devices,
    )
    return group, ranks.index(jax.process_index())


# ---------------------------------------------------------------------------
# Shared geometry helpers
# ---------------------------------------------------------------------------


def _certified_triangle_part(
    name: str,
    points: np.ndarray,
    cells: np.ndarray,
    /,
    *,
    contract: phx.SpatialCoordinateContract | None = None,
    vertex_ids: np.ndarray | None = None,
    cell_ids: np.ndarray | None = None,
    numeric_version: str | None = None,
) -> MeshPart:
    mesh = CellMesh(
        np.asarray(points, dtype=np.float64),
        (
            CellBlock(
                f"{name}-triangles",
                "triangle",
                np.asarray(cells, dtype=np.int64),
                global_ids=cell_ids,
            ),
        ),
        vertex_global_ids=vertex_ids,
        numeric_version=name if numeric_version is None else numeric_version,
    )
    result = phx.meshing.certify_cell_mesh(
        mesh,
        phx.SpatialCoordinateContract.si() if contract is None else contract,
    )
    return MeshPart(name, result)


def _cell_result(part: MeshPart, /) -> CellMeshingResult:
    assert isinstance(part.carrier, CellMeshingResult)
    return part.carrier


def _boundary_facet_ids(part: MeshPart, /) -> np.ndarray:
    mesh = _cell_result(part).mesh
    facet_dim = mesh.topological_dimension - 1
    ids = np.asarray(mesh.entity_set(facet_dim).entity_ids, dtype=np.int64)
    conn = mesh.connectivity
    if isinstance(conn, SimplicialConnectivity):
        mask = np.asarray(conn.boundary_masks[facet_dim], dtype=np.bool_)
    elif isinstance(conn, PolygonalConnectivity) and facet_dim == 1:
        mask = np.asarray(conn.boundary_edges, dtype=np.bool_)
    else:
        raise TypeError("Expected simplicial or polygonal connectivity.")
    return ids[mask]


def _grid_triangles(
    x0: float, y0: float, x1: float, y1: float, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    points = np.asarray([(x, y) for y in ys for x in xs], dtype=np.float64)
    tris: list[tuple[int, int, int]] = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            tris.extend(((a, b, c), (a, c, d)))
    return points, np.asarray(tris, dtype=np.int64)


def _identity_lineage(part: MeshPart, /) -> MeshLineage:
    mesh = _cell_result(part).mesh
    dim = mesh.topological_dimension
    entity_set = mesh.entity_set(dim)
    ids = np.asarray(entity_set.entity_ids, dtype=np.int64)
    return MeshLineage(
        mesh.topology_id,
        mesh.topology_id,
        (
            EntityLineage(
                dim,
                entity_set.entity_set_id,
                entity_set.entity_set_id,
                ids,
                ids,
                np.full(ids.shape, int(EntityLineageKind.PRESERVED), dtype=np.int8),
            ),
        ),
    )


def _sharded_part_from_owners(
    part: MeshPart,
    owners: np.ndarray,
    group: ExecutionGroup,
    rank: int,
    /,
    *,
    part_count: int | None = None,
    halo_width: int = 1,
    axis_name: str,
) -> tuple[MeshPart, MeshPartManifest]:
    n_parts = len(group.spec.process_indices) if part_count is None else part_count
    result = _cell_result(part)
    block = result.mesh.blocks[0]
    if rank < n_parts:
        distribution = MeshDistribution(
            part,
            phx.discretization.CellPartition(owners, n_parts),
            halo_width=halo_width,
        )
        rows = distribution.owner_local_cell_shard_rows(rank)
    else:
        rows = OwnerLocalCellShardRows(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            (np.empty((0, 2), dtype=np.int64),),
            (np.empty((0,), dtype=np.int64),),
        )
    assembly = prepare_owner_local_cell_shard(
        part.name,
        part.name,
        part.part_id,
        part.coordinate_contract,
        block.name,
        block.cell_kind,
        rows,
        group,
        axis_name=axis_name,
    )
    local_part = assembly.part(part.name)
    return local_part, MeshPartManifest.from_part(local_part)


def _single_owner_sharded_part(
    part: MeshPart,
    owner_rank: int,
    group: ExecutionGroup,
    rank: int,
    /,
    *,
    halo_width: int = 1,
    axis_name: str,
) -> tuple[MeshPart, MeshPartManifest]:
    result = _cell_result(part)
    block = result.mesh.blocks[0]
    if rank == owner_rank:
        cell_count = int(np.asarray(block.vertices).shape[0])
        distribution = MeshDistribution(
            part,
            phx.discretization.CellPartition(np.zeros((cell_count,), dtype=np.int32), 1),
            halo_width=halo_width,
        )
        rows = distribution.owner_local_cell_shard_rows(0)
    else:
        rows = OwnerLocalCellShardRows(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            (np.empty((0, 2), dtype=np.int64),),
            (np.empty((0,), dtype=np.int64),),
        )
    assembly = prepare_owner_local_cell_shard(
        part.name,
        part.name,
        part.part_id,
        part.coordinate_contract,
        block.name,
        block.cell_kind,
        rows,
        group,
        axis_name=axis_name,
    )
    local_part = assembly.part(part.name)
    return local_part, MeshPartManifest.from_part(local_part)


def _owned_boundary_facet_ids(view: OwnerLocalCellGeometry, /) -> np.ndarray:
    if np.asarray(view.cell_ids, dtype=np.int64).size == 0:
        return np.empty((0,), dtype=np.int64)
    _, facet_ids = view.entity_binding(1)
    facet_by_key = {
        tuple(sorted(int(row) for row in np.asarray(loop))): int(identifier)
        for identifier, loop in zip(
            np.asarray(facet_ids).tolist(),
            view.entity_vertex_loops(1, np.asarray(facet_ids)),
            strict=True,
        )
    }
    owned_ids = set(
        np.asarray(view.cell_ids, dtype=np.int64)[
            np.asarray(view.owned, dtype=np.bool_)
        ].tolist()
    )
    counts: dict[tuple[int, ...], int] = {}
    owned_keys: set[tuple[int, ...]] = set()
    for block in view.blocks:
        for identifier, verts in zip(
            np.asarray(block.cell_ids, dtype=np.int64).tolist(),
            np.asarray(block.vertices, dtype=np.int64).tolist(),
            strict=True,
        ):
            for skip in range(len(verts)):
                key = tuple(sorted(verts[:skip] + verts[skip + 1 :]))
                counts[key] = counts.get(key, 0) + 1
                if identifier in owned_ids:
                    owned_keys.add(key)
    return np.asarray(
        sorted(facet_by_key[key] for key in owned_keys if counts[key] == 1),
        dtype=np.int64,
    )


def _two_cell_forest_state(rank: int, /) -> OwnerLocalMigrationState:
    """Build a minimal 2-disjoint-triangle simplex forest shard for 2-rank tests."""
    all_coords = np.asarray(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (3.0, 0.0),
            (4.0, 0.0),
            (3.0, 1.0),
        ),
        dtype=np.float64,
    )
    all_cells = np.asarray(((0, 1, 2), (3, 4, 5)), dtype=np.int32)
    vertex_ids = np.arange(all_coords.shape[0], dtype=np.int64)
    cell_ids = np.arange(all_cells.shape[0], dtype=np.int64)
    layout = AdaptiveSimplexLayout(
        2,
        2,
        vertex_capacity=8,
        cell_capacity=4,
        protected_edge_capacity=1,
        coordinate_dtype=np.dtype(np.float64),
    )
    state = adaptive_simplex_state(
        layout,
        coordinates=all_coords,
        vertex_ids=vertex_ids,
        vertex_active=np.ones(vertex_ids.shape, dtype=np.bool_),
        vertex_parents=np.full((vertex_ids.size, 2), -1, dtype=np.int64),
        vertex_protected=np.zeros(vertex_ids.shape, dtype=np.bool_),
        cells=all_cells,
        tuples=all_cells,
        tags=np.full(cell_ids.shape, 2, dtype=np.int32),
        blocks=np.zeros(cell_ids.shape, dtype=np.int32),
        generations=np.zeros(cell_ids.shape, dtype=np.int32),
        parents=np.full(cell_ids.shape, -1, dtype=np.int64),
        children=np.full((cell_ids.size, 2), -1, dtype=np.int64),
        bisection_vertices=np.full(cell_ids.shape, -1, dtype=np.int64),
        cell_ids=cell_ids,
        cell_active=np.ones(cell_ids.shape, dtype=np.bool_),
        cell_classes=np.zeros(cell_ids.shape, dtype=np.int32),
        facet_classes=np.zeros((cell_ids.size, 3), dtype=np.int32),
        protected_edges=np.zeros((0, 2), dtype=np.int64),
        next_vertex_id=vertex_ids.size,
        next_cell_id=cell_ids.size,
    )
    cell_owners = np.asarray((0, 1), dtype=np.int32)
    vertex_owners = np.asarray((0, 0, 0, 1, 1, 1), dtype=np.int32)
    full = extract_simplex_forest(
        state, cell_owner_ranks=cell_owners, vertex_owner_ranks=vertex_owners
    )
    cell_mask = cell_owners == rank
    vertex_mask = vertex_owners == rank
    local_cell_ids = np.asarray(full.cell_ids, dtype=np.int64)[cell_mask]
    local_vertex_ids = np.asarray(full.vertex_ids, dtype=np.int64)[vertex_mask]
    forest = SimplexForestRecords(
        local_cell_ids,
        np.asarray(full.cell_owner_ranks, dtype=np.int32)[cell_mask],
        {name: np.asarray(value)[cell_mask] for name, value in full.cell_fields},
        local_vertex_ids,
        np.asarray(full.vertex_owner_ranks, dtype=np.int32)[vertex_mask],
        {name: np.asarray(value)[vertex_mask] for name, value in full.vertex_fields},
        np.empty((0, 2), dtype=np.int64),
        full.dimension,
        full.ambient_dimension,
        full.next_vertex_id,
        full.next_cell_id,
    )
    return OwnerLocalMigrationState(
        forest,
        cell_payloads={"mass": (local_cell_ids + 1).astype(np.float64)},
        vertex_payloads={"phi": (local_vertex_ids + 10).astype(np.float64)},
    )


# ---------------------------------------------------------------------------
# Collective commit decision includes local transport evidence
# ---------------------------------------------------------------------------


def _worker_transport_rollback() -> dict[str, Any]:
    group, rank = _group_from_runtime("overset-transport-commit")
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 2, 2)
    rec_pts, rec_tris = _grid_triangles(0.4, 0.4, 1.4, 1.4, 2, 2)
    donor_serial = _certified_triangle_part("donor", donor_pts, donor_tris)
    rec_serial = _certified_triangle_part("receptor", rec_pts, rec_tris)
    d_owners = np.arange(donor_tris.shape[0], dtype=np.int32) % 2
    r_owners = np.arange(rec_tris.shape[0], dtype=np.int32) % 2
    d_part, d_man = _sharded_part_from_owners(
        donor_serial, d_owners, group, rank, axis_name="transport_commit_d"
    )
    r_part, r_man = _sharded_part_from_owners(
        rec_serial, r_owners, group, rank, axis_name="transport_commit_r"
    )
    assembly = MeshAssembly(
        (d_part, r_part), global_parts=(d_man, r_man), local_rank=rank
    )
    assert isinstance(d_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_part.carrier, OwnerLocalCellGeometry)
    r_bdy = _owned_boundary_facet_ids(r_part.carrier)
    specs = (
        OversetPartSpec("donor", owner_rank=0),
        OversetPartSpec(
            "receptor",
            boundary=r_part.scope(1, r_bdy) if r_bdy.size else None,
            owner_rank=1,
        ),
    )
    initial = prepare_overset_connectivity(
        assembly,
        specs,
        policy=OversetPolicy(fringe_layers=1),
        execution_group=group,
        axis_name="transport_commit_conn",
    )
    field_spec = FiniteElementFieldSpec("u", lagrange_element("triangle", 1))
    recons: dict[str, Any] = {}
    coeff_ids: dict[str, np.ndarray] = {}
    discs: dict[str, FiniteElementDiscretization] = {}
    for p in (d_part, r_part):
        assert isinstance(p.carrier, OwnerLocalCellGeometry)
        mesh, geom = p.carrier.reconstruct_local_geometry()
        assert mesh is not None and geom is not None
        disc = FiniteElementPlan(mesh, field_spec, coordinate_spec=geom).prepare()
        discs[p.name] = disc
        recons[p.name] = _owner_local_reconstruction(p.carrier, disc, "u")
        coeff_ids[p.name] = _owner_local_coefficient_ids(disc, "u")
    previous = (
        prepare_overset_field_transfer(initial, recons, "u")
        .prepare_owner_local_exchange(
            coeff_ids,
            group,
            {"donor": d_part.carrier, "receptor": r_part.carrier},
            axis_name="transport_commit_exch",
        )
        .connectivity
    )
    # Build a valid next-epoch candidate via reregister + resolve.
    donor_pts2 = donor_pts.copy()
    donor_pts2[0] += np.asarray((0.01, 0.0), dtype=np.float64)
    donor_serial2 = _certified_triangle_part(
        "donor", donor_pts2, donor_tris, numeric_version="donor-step1"
    )
    d_part2, _ = _sharded_part_from_owners(
        donor_serial2, d_owners, group, rank, axis_name="transport_commit_d2"
    )
    assert isinstance(d_part2.carrier, OwnerLocalCellGeometry)
    cand_raw = previous.reregister(
        {"donor": d_part2},
        execution_group=group,
        axis_name="transport_commit_rereg",
    )
    mesh2, geom2 = d_part2.carrier.reconstruct_local_geometry()
    assert mesh2 is not None and geom2 is not None
    disc2 = FiniteElementPlan(mesh2, field_spec, coordinate_spec=geom2).prepare()
    recons2 = {
        "donor": _owner_local_reconstruction(d_part2.carrier, disc2, "u"),
        "receptor": recons["receptor"],
    }
    coeff_ids2 = {
        "donor": _owner_local_coefficient_ids(disc2, "u"),
        "receptor": coeff_ids["receptor"],
    }
    candidate = (
        prepare_overset_field_transfer(cand_raw, recons2, "u")
        .prepare_owner_local_exchange(
            coeff_ids2,
            group,
            {"donor": d_part2.carrier, "receptor": r_part.carrier},
            axis_name="transport_commit_exch2",
        )
        .connectivity
    )
    # Preserve epoch progression on candidate.
    from phydrax.meshing._overset import OversetConnectivity

    candidate = OversetConnectivity(
        candidate.assembly,
        candidate.specs,
        candidate.policy,
        candidate.blanking,
        candidate.receptors,
        candidate.packets,
        candidate.geometries,
        epoch=previous.epoch + 1,
        predecessor_id=previous.connectivity_id,
        connectivity_id=candidate.connectivity_id,
        global_conflict_count=candidate.conflict_count,
        global_ambiguous_count=candidate.ambiguous_count,
        donor_search_complete=True,
    )
    entries = list(previous.composition_entries())
    aux_old = CompositionEntry(
        jnp.asarray((1.0,), dtype=jnp.float64),
        entry_id="aux:inventory",
        role="physical-state",
        owner_id="aux",
        structure_id="aux-struct",
        revision_id="aux-rev-0",
        semantics_id="aux-mass",
    )
    aux_new = CompositionEntry(
        jnp.asarray((1.0,), dtype=jnp.float64),
        entry_id="aux:inventory",
        role="physical-state",
        owner_id="aux",
        structure_id="aux-struct",
        revision_id="aux-rev-1",
        semantics_id="aux-mass",
    )
    composition = Composition((*entries, aux_old), boundary_id="b0")
    # Rank 1 rejects the auxiliary transport while rank 0 accepts it!
    aux_transport = CompositionTransport(
        "physical-remap",
        (aux_old.entry_id,),
        (aux_new,),
        source_structure_ids=(aux_old.structure_id,),
        route_id="aux-route",
        successful=jnp.asarray(rank == 0, dtype=jnp.bool_),
    )
    motion = prepare_overset_motion_rebind(
        composition, previous, candidate, transports=(aux_transport,)
    )
    part_records = tuple(
        MovingOversetPoissonPart(
            name,
            disc2 if name == "donor" else discs[name],
            jnp.zeros(
                (
                    (disc2 if name == "donor" else discs[name])
                    .dof_maps[0]
                    .global_dof_count,
                ),
                dtype=jnp.float64,
            ),
            None,
            None,
            source_content=1.0,
            target_content=1.0,
            boundary_flux=-1.0,
            overset_flux=0.0,
            linear_residual=0.0,
            flux_defect=0.0,
            overlap_defect=None,
            accepted=True,
            reanalysis_id=f"reanalysis-{name}",
        )
        for name in ("donor", "receptor")
    )
    # Even if constructed with collective_accepted=True (as before transport check),
    # commit() MUST vote on local transport acceptance so EVERY rank rolls back!
    update = PreparedMovingOversetPoissonUpdate(
        previous,
        candidate,
        part_records,
        motion,
        group,
        collective_accepted=True,
    )
    receipt = update.commit(accepted_boundary=True)
    return {
        "rank": rank,
        "published": bool(receipt.published),
        "retained_original": receipt.composition is composition,
    }


def test_moving_overset_commit_rolls_back_all_owners_on_local_transport_rejection(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 2, "_worker_transport_rollback")
    assert len(results) == 2
    for row in results:
        assert row["published"] is False, (
            f"Rank {row['rank']} published despite peer transport rejection!"
        )
        assert row["retained_original"] is True


# ---------------------------------------------------------------------------
# Migration ID binds source and target owner placement maps
# ---------------------------------------------------------------------------


def _worker_migration_id_placement() -> dict[str, Any]:
    group, rank = _group_from_runtime("migration-placement")
    state = _two_cell_forest_state(rank)
    v_self = np.arange(3 * rank, 3 * rank + 3, dtype=np.int64)
    # Candidate 1: identity placement (rank 0 keeps cell 0 / verts 0..2; rank 1 keeps cell 1 / verts 3..5).
    ident = prepare_ownerlocal_migration(
        state,
        np.asarray((rank,), dtype=np.int32),
        np.full((3,), rank, dtype=np.int32),
        np.asarray((rank,), dtype=np.int64),
        v_self,
        group,
        axis_name="migration_placement_mig",
    )
    # Candidate 2: swapped placement (rank 0 <-> rank 1).
    other = 1 - rank
    v_other = np.arange(3 * other, 3 * other + 3, dtype=np.int64)
    swapped = prepare_ownerlocal_migration(
        state,
        np.asarray((other,), dtype=np.int32),
        np.full((3,), other, dtype=np.int32),
        np.asarray((other,), dtype=np.int64),
        v_other,
        group,
        axis_name="migration_placement_mig",
    )
    # Rank 0 submits identity; rank 1 submits swapped -> MUST be rejected collectively!
    mixed_rejected = False
    try:
        accept_ownerlocal_migration(
            ident if rank == 0 else swapped,
            group,
            axis_name="migration_placement_accept_mixed",
        )
    except ValueError:
        mixed_rejected = True
    # Matching swapped placement succeeds cleanly.
    accepted = accept_ownerlocal_migration(
        swapped, group, axis_name="migration_placement_accept_swapped"
    )
    return {
        "rank": rank,
        "ident_id": ident.evidence.migration_id,
        "swapped_id": swapped.evidence.migration_id,
        "mixed_rejected": mixed_rejected,
        "swapped_cells": np.asarray(accepted.forest.cell_ids, dtype=np.int64).tolist(),
    }


def test_migration_id_binds_owner_placement_and_rejects_mismatched_accept(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 2, "_worker_migration_id_placement")
    assert results[0]["ident_id"] == results[1]["ident_id"]
    assert results[0]["swapped_id"] == results[1]["swapped_id"]
    assert results[0]["ident_id"] != results[0]["swapped_id"]
    assert all(row["mixed_rejected"] for row in results)
    assert results[0]["swapped_cells"] == [1]
    assert results[1]["swapped_cells"] == [0]


# ---------------------------------------------------------------------------
# repack_simplex_restart cross-checks forest vs directory destination owners
# ---------------------------------------------------------------------------


def _worker_restart_directory_crosscheck() -> dict[str, Any]:
    group, rank = _group_from_runtime("restart-directory-crosscheck")
    state = _two_cell_forest_state(rank)
    c_ids = np.asarray((rank,), dtype=np.int64)
    v_ids = np.arange(3 * rank, 3 * rank + 3, dtype=np.int64)
    witness = ShardedOwnerDirectoryWitness(
        group,
        rank,
        "restart-crosscheck-manifest",
        "restart-crosscheck-dir",
        v_ids,
        np.full(v_ids.shape, rank, dtype=np.int32),
        np.ones(v_ids.shape, dtype=np.bool_),
        c_ids,
        np.full(c_ids.shape, rank, dtype=np.int32),
        v_ids,
        np.full(v_ids.shape, rank, dtype=np.int32),
        axis_name="restart_crosscheck_init_dir",
    )
    shard_local = ShardedOwnerDirectoryData.from_witness(witness)
    # Build complete archive shards using variable-length gather (hash-sharded sizes can differ).
    other = 1 - rank
    other_c = np.asarray((other,), dtype=np.int64)
    other_v = np.arange(3 * other, 3 * other + 3, dtype=np.int64)

    def _gather_dir_pairs(
        ids: Any, owners: Any, axis: str
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        ids_np = np.asarray(ids, dtype=np.int64)
        own_np = np.asarray(owners, dtype=np.int64)
        packed = (
            np.stack((ids_np, own_np), axis=1)
            if ids_np.size
            else np.empty((0, 2), dtype=np.int64)
        )
        gathered = _owner_local_all_gather_rows(packed, group.devices, axis)
        return tuple(
            (
                np.asarray(rows[:, 0], dtype=np.int64),
                np.asarray(rows[:, 1], dtype=np.int32),
            )
            for rows in gathered
        )

    all_src = _gather_dir_pairs(
        shard_local.source_directory_ids,
        shard_local.source_directory_owner_ranks,
        "restart_crosscheck_gather_src",
    )
    all_cell = _gather_dir_pairs(
        shard_local.cell_directory_ids,
        shard_local.cell_directory_owner_ranks,
        "restart_crosscheck_gather_cell",
    )
    all_vert = _gather_dir_pairs(
        shard_local.vertex_directory_ids,
        shard_local.vertex_directory_owner_ranks,
        "restart_crosscheck_gather_vert",
    )
    shards = tuple(
        ShardedOwnerDirectoryData(
            shard_local.source_manifest_id,
            shard_local.group_id,
            r,
            2,
            all_src[r][0],
            all_src[r][1],
            all_cell[r][0],
            all_cell[r][1],
            all_vert[r][0],
            all_vert[r][1],
            shard_local.source_shard_records,
            shard_local.cell_shard_records,
            shard_local.vertex_shard_records,
            shard_local.source_directory_id,
            shard_local.cell_directory_id,
            shard_local.vertex_directory_id,
        )
        for r in range(2)
    )
    # Retain original forest placement (rank keeps cell `rank`),
    # but SWAP cell owners in the directory inputs!
    swapped_cell_rejected = False
    try:
        repack_simplex_restart(
            state,
            shards,
            np.asarray((rank,), dtype=np.int32),
            np.full((3,), rank, dtype=np.int32),
            c_ids,
            v_ids,
            group,
            v_ids,
            np.full(v_ids.shape, rank, dtype=np.int32),
            np.ones(v_ids.shape, dtype=np.bool_),
            other_c,
            np.full(other_c.shape, rank, dtype=np.int32),
            v_ids,
            np.full(v_ids.shape, rank, dtype=np.int32),
            directory_entry_id="restart-crosscheck-dir",
            axis_name="restart_crosscheck_bad_cells",
        )
    except ValueError:
        swapped_cell_rejected = True

    # Also test swapped vertex owners in directory inputs!
    swapped_vertex_rejected = False
    try:
        repack_simplex_restart(
            state,
            shards,
            np.asarray((rank,), dtype=np.int32),
            np.full((3,), rank, dtype=np.int32),
            c_ids,
            v_ids,
            group,
            v_ids,
            np.full(v_ids.shape, rank, dtype=np.int32),
            np.ones(v_ids.shape, dtype=np.bool_),
            c_ids,
            np.full(c_ids.shape, rank, dtype=np.int32),
            other_v,
            np.full(other_v.shape, rank, dtype=np.int32),
            directory_entry_id="restart-crosscheck-dir",
            axis_name="restart_crosscheck_bad_verts",
        )
    except ValueError:
        swapped_vertex_rejected = True

    # Matching forest & directory succeeds cleanly.
    repacked = repack_simplex_restart(
        state,
        shards,
        np.asarray((rank,), dtype=np.int32),
        np.full((3,), rank, dtype=np.int32),
        c_ids,
        v_ids,
        group,
        v_ids,
        np.full(v_ids.shape, rank, dtype=np.int32),
        np.ones(v_ids.shape, dtype=np.bool_),
        c_ids,
        np.full(c_ids.shape, rank, dtype=np.int32),
        v_ids,
        np.full(v_ids.shape, rank, dtype=np.int32),
        directory_entry_id="restart-crosscheck-dir",
        axis_name="restart_crosscheck_ok",
    )
    return {
        "rank": rank,
        "swapped_cell_rejected": swapped_cell_rejected,
        "swapped_vertex_rejected": swapped_vertex_rejected,
        "ok_id": repacked.repack_id,
    }


def test_repack_simplex_restart_rejects_mismatched_forest_and_directory_owners(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 2, "_worker_restart_directory_crosscheck")
    assert all(row["swapped_cell_rejected"] for row in results)
    assert all(row["swapped_vertex_rejected"] for row in results)
    assert results[0]["ok_id"] == results[1]["ok_id"]


# ---------------------------------------------------------------------------
# MeshDistributionTransition.composition_transport uses per-row tolerances
# ---------------------------------------------------------------------------


def test_composition_transport_checks_each_row_independently() -> None:
    pts, tris = _grid_triangles(0.0, 0.0, 2.0, 1.0, 2, 1)  # 4 cells
    part = _certified_triangle_part("strip", pts, tris)
    policy = MeshPartitionPolicy(MeshPartitionKind.PROVIDER, 2)
    source_dist = prepare_mesh_distribution(
        part, policy=policy, ownership=np.asarray((0, 1, 0, 1), dtype=np.int32)
    )
    transition = prepare_distribution_transition(
        source_dist,
        part,
        _identity_lineage(part),
        policy=policy,
        ownership=np.asarray((0, 0, 1, 1), dtype=np.int32),
    )
    values = np.asarray((float(2**60), 1.0, 2.0, 3.0), dtype=np.float64)
    swapped = np.asarray((float(2**60), 2.0, 1.0, 3.0), dtype=np.float64)

    def make_entry(dist: MeshDistribution, arr: np.ndarray, rev: str) -> CompositionEntry:
        return CompositionEntry(
            jnp.asarray(arr),
            entry_id="cell/content",
            role="physical-state",
            owner_id="test",
            structure_id=dist.distribution_id,
            revision_id=rev,
            semantics_id="cell.mass",
        )

    src_entry = make_entry(transition.source, values, "src")
    ok_transport = transition.composition_transport(
        src_entry, make_entry(transition.target, values, "ok")
    )
    bad_transport = transition.composition_transport(
        src_entry, make_entry(transition.target, swapped, "swapped")
    )
    assert bool(ok_transport.successful) is True
    assert bool(bad_transport.successful) is False

    # Also verify multi-component arrays isolate tolerances per component & row.
    multi_src = np.stack((values, np.asarray((1.0, 2.0, 3.0, 4.0))), axis=1)
    multi_bad = multi_src.copy()
    multi_bad[1, 1], multi_bad[2, 1] = multi_bad[2, 1], multi_bad[1, 1]
    bad_multi = transition.composition_transport(
        make_entry(transition.source, multi_src, "msrc"),
        make_entry(transition.target, multi_bad, "mbad"),
    )
    assert bool(bad_multi.successful) is False


# ---------------------------------------------------------------------------
# prepare_distribution_transition preserves actual partition feasibility
# ---------------------------------------------------------------------------


def test_prepare_distribution_transition_propagates_partition_feasibility() -> None:
    pts, tris = _grid_triangles(0.0, 0.0, 1.0, 1.0, 1, 1)  # 2 triangles
    part = _certified_triangle_part("two-cells", pts, tris)
    policy = MeshPartitionPolicy(MeshPartitionKind.PROVIDER, 2, maximum_imbalance=1.05)
    weights = np.asarray((9.0, 1.0), dtype=np.float64)
    owners = np.asarray((0, 1), dtype=np.int32)
    initial = prepare_mesh_distribution(
        part, policy=policy, cell_weights=weights, ownership=owners
    )
    assert initial.evidence.feasible is False
    assert float(initial.evidence.imbalance) == pytest.approx(1.8)

    transition = prepare_distribution_transition(
        initial,
        part,
        _identity_lineage(part),
        policy=policy,
        cell_weights=weights,
        ownership=owners,
    )
    assert transition.target.evidence.feasible is False
    assert float(transition.target.evidence.imbalance) == pytest.approx(1.8)

    # Balanced weights remain feasible.
    balanced = prepare_distribution_transition(
        initial,
        part,
        _identity_lineage(part),
        policy=policy,
        cell_weights=np.asarray((1.0, 1.0), dtype=np.float64),
        ownership=owners,
    )
    assert balanced.target.evidence.feasible is True


# ---------------------------------------------------------------------------
# Rigid frame transform direction (_to_source) in serial & owner-local search
# ---------------------------------------------------------------------------


def test_serial_overset_search_and_transfer_with_nonzero_translation() -> None:
    shift = np.asarray((5.0, -3.0), dtype=np.float64)
    # Donor local coords in [-5.5, -4.5] x [2.5, 4.5] -> physical x + shift = [-0.5, 0.5] x [-0.5, 1.5]
    donor_pts, donor_tris = _grid_triangles(
        -0.5 - shift[0], -0.5 - shift[1], 0.5 - shift[0], 1.5 - shift[1], 2, 2
    )
    # Receptor local coords in [-0.2, 0.2] x [0.2, 0.8] -> physical = same (R=I, t=0)
    rec_pts, rec_tris = _grid_triangles(-0.2, 0.2, 0.2, 0.8, 1, 1)
    donor = _certified_triangle_part("donor", donor_pts, donor_tris)
    receptor = _certified_triangle_part("receptor", rec_pts, rec_tris)
    boundary = receptor.scope(1, _boundary_facet_ids(receptor))
    connectivity = prepare_overset_connectivity(
        MeshAssembly((donor, receptor)),
        (
            OversetPartSpec(
                "donor",
                image_rotation=np.eye(2, dtype=np.float64),
                image_translation=shift,
            ),
            OversetPartSpec("receptor", boundary=boundary),
        ),
        policy=OversetPolicy(fringe_layers=1),
    )
    assert connectivity.complete
    assert connectivity.orphan_count == 0
    assert len(connectivity.packets) == 1
    packet = connectivity.packets[0]
    np.testing.assert_allclose(
        np.asarray(packet.query_points, dtype=np.float64),
        np.asarray(packet.target_points, dtype=np.float64) - shift,
        rtol=0.0,
        atol=1e-12,
    )
    donor_res = _cell_result(donor)
    fe_disc = FiniteElementPlan(
        donor_res.mesh,
        FiniteElementFieldSpec("u", lagrange_element("triangle", 1)),
        coordinate_spec=donor_res.geometry,
    ).prepare()
    transfer = prepare_overset_field_transfer(
        connectivity, {"donor": fe_disc}, "u", value_action="invariant"
    )
    # Define affine field in donor physical frame: u(x_phys) = 2*x_phys + 3*y_phys + 1.
    dof_phys = np.asarray(fe_disc.dof_maps[0].dof_coordinates, dtype=np.float64) + shift
    coeffs = jnp.asarray(2.0 * dof_phys[:, 0] + 3.0 * dof_phys[:, 1] + 1.0)
    evaluated = np.asarray(
        transfer.apply({"donor": coeffs})["receptor"], dtype=np.float64
    )
    target_pts = np.asarray(packet.target_points, dtype=np.float64)
    expected = 2.0 * target_pts[:, 0] + 3.0 * target_pts[:, 1] + 1.0
    np.testing.assert_allclose(evaluated, expected, rtol=0.0, atol=1e-12)


def _worker_owner_local_translated_search() -> dict[str, Any]:
    group, rank = _group_from_runtime("overset-owner-local-translation")
    shift = np.asarray((5.0, -3.0), dtype=np.float64)
    donor_pts, donor_tris = _grid_triangles(
        -0.5 - shift[0], -0.5 - shift[1], 0.5 - shift[0], 1.5 - shift[1], 2, 2
    )
    rec_pts, rec_tris = _grid_triangles(-0.2, 0.2, 0.2, 0.8, 1, 1)
    donor_serial = _certified_triangle_part("donor", donor_pts, donor_tris)
    rec_serial = _certified_triangle_part("receptor", rec_pts, rec_tris)
    d_owners = np.arange(donor_tris.shape[0], dtype=np.int32) % 2
    r_owners = np.arange(rec_tris.shape[0], dtype=np.int32) % 2
    d_part, d_man = _sharded_part_from_owners(
        donor_serial, d_owners, group, rank, axis_name="translated_search_d"
    )
    r_part, r_man = _sharded_part_from_owners(
        rec_serial, r_owners, group, rank, axis_name="translated_search_r"
    )
    assembly = MeshAssembly(
        (d_part, r_part), global_parts=(d_man, r_man), local_rank=rank
    )
    assert isinstance(d_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_part.carrier, OwnerLocalCellGeometry)
    r_bdy = _owned_boundary_facet_ids(r_part.carrier)
    specs = (
        OversetPartSpec(
            "donor",
            owner_rank=0,
            image_rotation=np.eye(2, dtype=np.float64),
            image_translation=shift,
        ),
        OversetPartSpec(
            "receptor",
            boundary=r_part.scope(1, r_bdy) if r_bdy.size else None,
            owner_rank=1,
        ),
    )
    candidate = prepare_overset_connectivity(
        assembly,
        specs,
        policy=OversetPolicy(fringe_layers=1),
        execution_group=group,
        axis_name="translated_search_conn",
    )
    field_spec = FiniteElementFieldSpec("u", lagrange_element("triangle", 1))
    d_mesh, d_geom = d_part.carrier.reconstruct_local_geometry()
    assert d_mesh is not None and d_geom is not None
    d_disc = FiniteElementPlan(d_mesh, field_spec, coordinate_spec=d_geom).prepare()
    d_recon = _owner_local_reconstruction(d_part.carrier, d_disc, "u")
    d_ids = _owner_local_coefficient_ids(d_disc, "u")
    transfer = prepare_overset_field_transfer(
        candidate, {"donor": d_recon}, "u", value_action="invariant"
    )
    exchange = transfer.prepare_owner_local_exchange(
        {"donor": d_ids},
        group,
        {"donor": d_part.carrier, "receptor": r_part.carrier},
        axis_name="translated_search_exch",
    )
    return {
        "rank": rank,
        "complete": bool(exchange.connectivity.complete),
        "orphans": int(exchange.connectivity.orphan_count),
    }


def test_owner_local_overset_search_with_nonzero_translation(tmp_path: Path) -> None:
    results = _run_multiprocess(tmp_path, 2, "_worker_owner_local_translated_search")
    assert all(row["complete"] and row["orphans"] == 0 for row in results)


# ---------------------------------------------------------------------------
# prepare_overset_conservative_remap requires compatible spatial_id
# ---------------------------------------------------------------------------


def test_conservative_remap_rejects_incompatible_coordinate_contracts() -> None:
    pts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    tris = np.asarray(((0, 1, 2),), dtype=np.int64)
    meters = phx.SpatialCoordinateContract.si()
    millimeters = phx.SpatialCoordinateContract(phx.units.MILLIMETER)
    assert meters.spatial_id != millimeters.spatial_id
    part_m = _certified_triangle_part("tri-m", pts, tris, contract=meters)
    part_mm = _certified_triangle_part("tri-mm", pts, tris, contract=millimeters)
    with pytest.raises(ValueError, match="coordinate contracts"):
        prepare_overset_conservative_remap(part_m, part_mm)


# ---------------------------------------------------------------------------
# prepare_owner_local_finite_volume_overset transforms receptor to donor frame
# ---------------------------------------------------------------------------


def _worker_fv_overset_rigid_frame() -> dict[str, Any]:
    group, rank = _group_from_runtime("fv-overset-rigid-frame")
    # Half-turn R = -I with offset t = (10, 10) is self-inverse!
    # Donor local: [0, 2]^2 -> physical: [0, 2]^2 (R=I, t=0).
    # Receptor local: [8.4, 9.6]^2 -> physical via (-I)x + (10, 10): [0.4, 1.6]^2!
    # Notice local boxes [0, 2]^2 and [8.4, 9.6]^2 are COMPLETELY DISJOINT!
    half_turn = -np.eye(2, dtype=np.float64)
    offset = np.asarray((10.0, 10.0), dtype=np.float64)
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 2, 2)
    rec_pts, rec_tris = _grid_triangles(8.4, 8.4, 9.6, 9.6, 2, 2)
    donor_serial = _certified_triangle_part(
        "donor",
        donor_pts,
        donor_tris,
        vertex_ids=np.arange(donor_pts.shape[0], dtype=np.int64),
        cell_ids=np.arange(donor_tris.shape[0], dtype=np.int64),
    )
    rec_serial = _certified_triangle_part(
        "receptor",
        rec_pts,
        rec_tris,
        vertex_ids=np.arange(100, 100 + rec_pts.shape[0], dtype=np.int64),
        cell_ids=np.arange(100, 100 + rec_tris.shape[0], dtype=np.int64),
    )
    d_owners = np.arange(donor_tris.shape[0], dtype=np.int32) % 2
    r_owners = np.arange(rec_tris.shape[0], dtype=np.int32) % 2
    d_part, d_man = _sharded_part_from_owners(
        donor_serial, d_owners, group, rank, axis_name="fv_rigid_frame_d"
    )
    r_part, r_man = _sharded_part_from_owners(
        rec_serial, r_owners, group, rank, axis_name="fv_rigid_frame_r"
    )
    assembly = MeshAssembly(
        (d_part, r_part), global_parts=(d_man, r_man), local_rank=rank
    )
    assert isinstance(d_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_part.carrier, OwnerLocalCellGeometry)
    r_bdy = _owned_boundary_facet_ids(r_part.carrier)
    specs = (
        OversetPartSpec("donor", owner_rank=0),
        OversetPartSpec(
            "receptor",
            boundary=r_part.scope(1, r_bdy) if r_bdy.size else None,
            owner_rank=1,
            image_rotation=half_turn,
            image_translation=offset,
        ),
    )
    candidate = prepare_overset_connectivity(
        assembly,
        specs,
        policy=OversetPolicy(fringe_layers=1),
        execution_group=group,
        axis_name="fv_rigid_frame_conn",
    )
    d_block = d_part.carrier.blocks[0]
    d_recon = prepare_owner_local_finite_volume_field_reconstruction(
        d_part.carrier, d_block.name, "state"
    )
    transfer = prepare_overset_field_transfer(
        candidate, {"donor": d_recon}, "state", value_action="invariant"
    )
    exchange = transfer.prepare_owner_local_exchange(
        {"donor": np.asarray(d_block.cell_ids, dtype=np.int64)},
        group,
        {"donor": d_part.carrier, "receptor": r_part.carrier},
        axis_name="fv_rigid_frame_exch",
    )
    coupling = prepare_owner_local_finite_volume_overset(
        exchange.connectivity,
        {"donor": d_part.carrier, "receptor": r_part.carrier},
        "donor",
        "receptor",
        group,
        component_names=("rho",),
        field_name="state",
        axis_name="fv_rigid_frame_fv",
    )
    return {
        "rank": rank,
        "routed_count": int(coupling.overset.receptor_cells.size),
        "coverage_status": str(coupling.overset.coverage_status),
    }


def test_transformed_fringe_submesh_places_receptor_into_donor_frame() -> None:
    half_turn = -np.eye(2, dtype=np.float64)
    offset = np.asarray((10.0, 10.0), dtype=np.float64)
    donor_spec = OversetPartSpec("donor")
    receptor_spec = OversetPartSpec(
        "receptor", image_rotation=half_turn, image_translation=offset
    )
    fringe_pts = np.asarray(((8.4, 8.4), (9.6, 8.4), (8.4, 9.6)), dtype=np.float64)
    fringe = CellMesh(
        fringe_pts,
        (
            CellBlock(
                "fringe",
                "triangle",
                np.asarray(((0, 1, 2),), dtype=np.int64),
                global_ids=np.asarray((100,), dtype=np.int64),
            ),
        ),
    )
    transformed = _transformed_fringe_submesh(fringe, donor_spec, receptor_spec)
    # Physical point (-I)x + (10, 10) maps (8.4, 8.4) -> (1.6, 1.6), etc.
    expected = fringe_pts @ half_turn.T + offset
    np.testing.assert_allclose(
        np.asarray(transformed.coordinates, dtype=np.float64), expected, atol=1e-14
    )
    # Signed area stays positive under proper rotation.
    pts = np.asarray(transformed.coordinates, dtype=np.float64)
    v = np.asarray(transformed.blocks[0].vertices, dtype=np.int64)[0]
    area2 = (pts[v[1], 0] - pts[v[0], 0]) * (pts[v[2], 1] - pts[v[0], 1]) - (
        pts[v[1], 1] - pts[v[0], 1]
    ) * (pts[v[2], 0] - pts[v[0], 0])
    assert area2 > 0.0


@pytest.mark.skipif(
    not meshcore_available(), reason="requires meshcore common refinement"
)
def test_owner_local_fv_overset_intersects_in_shared_physical_frame(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 2, "_worker_fv_overset_rigid_frame")
    assert sum(row["routed_count"] for row in results) > 0
    assert all(row["coverage_status"] == "complete" for row in results)


# ---------------------------------------------------------------------------
# _periodic_image_overlap uses dimensionally scaled tolerance & nonempty routes
# ---------------------------------------------------------------------------


def test_periodic_image_overlap_rejects_uncovered_tiny_cell_without_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from phydrax.geometry._supermesh import CommonRefinementStatus
    from phydrax.meshing import _overset_finite_volume as fv_mod

    donor_pts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    donor_mesh = CellMesh(
        donor_pts,
        (
            CellBlock(
                "donor",
                "triangle",
                np.asarray(((0, 1, 2),), dtype=np.int64),
                global_ids=np.asarray((10,), dtype=np.int64),
            ),
        ),
    )
    h = 1.0e-7  # Well-shaped triangle of area 5e-15 < 64 * eps (~1.42e-14)!
    fringe_pts = np.asarray(
        (
            (0.1, 0.1),
            (0.3, 0.1),
            (0.1, 0.3),
            (5.0, 5.0),
            (5.0 + h, 5.0),
            (5.0, 5.0 + h),
        ),
        dtype=np.float64,
    )
    fringe_mesh = CellMesh(
        fringe_pts,
        (
            CellBlock(
                "fringe",
                "triangle",
                np.asarray(((0, 1, 2), (3, 4, 5)), dtype=np.int64),
                global_ids=np.asarray((100, 101), dtype=np.int64),
            ),
        ),
    )

    def fake_partial_refinement(
        source: CellMesh, target: CellMesh, /, *, policy: Any
    ) -> Any:
        del source, target, policy
        return SimpleNamespace(
            status=CommonRefinementStatus.SUCCESS,
            source_cell_global_ids=np.asarray((10,), dtype=np.int64),
            target_cell_global_ids=np.asarray((0, 1), dtype=np.int64),
            target_offsets=np.asarray((0, 1, 1), dtype=np.int64),
            source_cells=np.asarray((0,), dtype=np.int64),
            volumes=np.asarray((0.02,), dtype=np.float64),
            target_measures=np.asarray((0.02, 0.5 * h * h), dtype=np.float64),
        )

    monkeypatch.setattr(fv_mod, "prepare_common_refinement", fake_partial_refinement)
    routes, status, uncovered = _periodic_image_overlap(donor_mesh, fringe_mesh, None)
    assert status == "gap"
    assert 101 in uncovered
    assert 100 in routes and 101 not in routes


@pytest.mark.skipif(
    not meshcore_available(), reason="requires meshcore common refinement"
)
def test_periodic_image_overlap_does_not_mark_uncovered_tiny_cell_covered() -> None:
    # Resident donor covers [0, 1]^2.
    donor_pts = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    donor_mesh = CellMesh(
        donor_pts,
        (
            CellBlock(
                "donor",
                "triangle",
                np.asarray(((0, 1, 2),), dtype=np.int64),
                global_ids=np.asarray((10,), dtype=np.int64),
            ),
        ),
    )
    # Receptor has one covered normal triangle inside [0, 1]^2 and one tiny well-shaped
    # triangle of area 5e-15 strictly OUTSIDE the resident donor (e.g., at x=5.0).
    h = 1.0e-7
    fringe_pts = np.asarray(
        (
            (0.1, 0.1),
            (0.3, 0.1),
            (0.1, 0.3),
            (5.0, 5.0),
            (5.0 + h, 5.0),
            (5.0, 5.0 + h),
        ),
        dtype=np.float64,
    )
    fringe_mesh = CellMesh(
        fringe_pts,
        (
            CellBlock(
                "fringe",
                "triangle",
                np.asarray(((0, 1, 2), (3, 4, 5)), dtype=np.int64),
                global_ids=np.asarray((100, 101), dtype=np.int64),
            ),
        ),
    )
    routes, status, uncovered = _periodic_image_overlap(donor_mesh, fringe_mesh, None)
    assert status == "gap"
    assert 101 in uncovered
    assert 100 in routes and 101 not in routes


# ---------------------------------------------------------------------------
# Serial PreparedOversetFieldTransfer uses winning donor cell for FV side
# ---------------------------------------------------------------------------


def test_serial_fv_field_transfer_resolves_shared_edge_winning_cell() -> None:
    # Donor: unit square split into 2 triangles sharing diagonal (0,0)-(1,1):
    # cell 0 = (0,0)-(1,0)-(1,1), cell 1 = (0,0)-(1,1)-(0,1).
    donor_pts = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64
    )
    donor_tris = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
    fv_disc = UnstructuredFiniteVolumePlan(
        donor_pts, triangles=donor_tris, field_name="density"
    ).prepare()
    donor = MeshPart(
        "donor",
        phx.meshing.certify_cell_mesh(fv_disc.mesh, phx.SpatialCoordinateContract.si()),
    )
    # Receptor triangle with a boundary vertex right on the shared diagonal (0.5, 0.5)
    # plus vertices inside cell 1 (0.3, 0.6) and inside cell 0 (0.6, 0.3) in CCW order so
    # BOTH cells win distinct vertices in the same packet (testing multi-cell side conflict too!).
    rec_pts = np.asarray(((0.5, 0.5), (0.3, 0.6), (0.6, 0.3)), dtype=np.float64)
    rec_tris = np.asarray(((0, 1, 2),), dtype=np.int64)
    receptor = _certified_triangle_part("receptor", rec_pts, rec_tris)
    connectivity = prepare_overset_connectivity(
        MeshAssembly((donor, receptor)),
        (
            OversetPartSpec("donor"),
            OversetPartSpec(
                "receptor", boundary=receptor.scope(1, _boundary_facet_ids(receptor))
            ),
        ),
        policy=OversetPolicy(fringe_layers=1),
    )
    assert connectivity.complete
    fv_recon = prepare_finite_volume_field_reconstruction(
        fv_disc, PiecewiseConstantReconstruction()
    )
    transfer = prepare_overset_field_transfer(
        connectivity, {"donor": fv_recon}, "density"
    )
    donor_values = jnp.asarray(((3.0,), (11.0,)), dtype=jnp.float64)
    output = np.asarray(
        transfer.apply({"donor": donor_values})["receptor"], dtype=np.float64
    )
    evidence = connectivity.receptors_of("receptor")
    winning_cells = np.asarray(evidence.donor_cells, dtype=np.int64)
    donor_vals_np = np.asarray(donor_values, dtype=np.float64)
    np.testing.assert_allclose(output, donor_vals_np[winning_cells], rtol=0.0, atol=1e-14)

    # Check transpose scatters strictly to the winning cell for the shared-edge receptor!
    shared_slot = int(
        np.flatnonzero(
            np.all(
                np.isclose(
                    np.asarray(_cell_result(receptor).mesh.coordinates)[
                        np.asarray(evidence.receptor_rows, dtype=np.int64)
                    ],
                    (0.5, 0.5),
                ),
                axis=1,
            )
        )[0]
    )
    cotangent = np.zeros_like(output)
    cotangent[shared_slot, 0] = 7.0
    scattered = np.asarray(
        transfer.transpose({"receptor": jnp.asarray(cotangent)})["donor"],
        dtype=np.float64,
    )
    winner = int(winning_cells[shared_slot])
    expected_scatter = np.zeros((2, 1), dtype=np.float64)
    expected_scatter[winner, 0] = 7.0
    np.testing.assert_allclose(scattered, expected_scatter, rtol=0.0, atol=1e-14)
    duality = transfer.duality_evidence({"donor": donor_values}, {"receptor": cotangent})
    assert bool(duality.valid) and bool(duality.finite)
    assert float(duality.residual) <= 1e-13


# ---------------------------------------------------------------------------
# prepare_owner_local_finite_volume_overset checks view revisions vs connectivity
# ---------------------------------------------------------------------------


def _worker_fv_overset_stale_view() -> dict[str, Any]:
    group, rank = _group_from_runtime("fv-overset-stale-view")
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 2, 2)
    rec_pts, rec_tris = _grid_triangles(0.4, 0.4, 1.4, 1.4, 2, 2)
    donor_serial = _certified_triangle_part(
        "donor",
        donor_pts,
        donor_tris,
        vertex_ids=np.arange(donor_pts.shape[0], dtype=np.int64),
        cell_ids=np.arange(donor_tris.shape[0], dtype=np.int64),
    )
    rec_serial = _certified_triangle_part(
        "receptor",
        rec_pts,
        rec_tris,
        vertex_ids=np.arange(100, 100 + rec_pts.shape[0], dtype=np.int64),
        cell_ids=np.arange(100, 100 + rec_tris.shape[0], dtype=np.int64),
    )
    # Build moved receptor with identical cell IDs & topology, shifted coordinates!
    rec_moved_serial = _certified_triangle_part(
        "receptor",
        rec_pts + np.asarray((0.05, 0.0), dtype=np.float64),
        rec_tris,
        vertex_ids=np.arange(100, 100 + rec_pts.shape[0], dtype=np.int64),
        cell_ids=np.arange(100, 100 + rec_tris.shape[0], dtype=np.int64),
        numeric_version="receptor-moved",
    )
    d_owners = np.arange(donor_tris.shape[0], dtype=np.int32) % 2
    r_owners = np.arange(rec_tris.shape[0], dtype=np.int32) % 2
    d_part, d_man = _sharded_part_from_owners(
        donor_serial, d_owners, group, rank, axis_name="fv_stale_view_d"
    )
    r_part, r_man = _sharded_part_from_owners(
        rec_serial, r_owners, group, rank, axis_name="fv_stale_view_r"
    )
    r_moved_part, _ = _sharded_part_from_owners(
        rec_moved_serial, r_owners, group, rank, axis_name="fv_stale_view_r2"
    )
    assembly = MeshAssembly(
        (d_part, r_part), global_parts=(d_man, r_man), local_rank=rank
    )
    assert isinstance(d_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_moved_part.carrier, OwnerLocalCellGeometry)
    r_bdy = _owned_boundary_facet_ids(r_part.carrier)
    specs = (
        OversetPartSpec("donor", owner_rank=0),
        OversetPartSpec(
            "receptor",
            boundary=r_part.scope(1, r_bdy) if r_bdy.size else None,
            owner_rank=1,
        ),
    )
    candidate = prepare_overset_connectivity(
        assembly,
        specs,
        policy=OversetPolicy(fringe_layers=1),
        execution_group=group,
        axis_name="fv_stale_view_conn",
    )
    # Pass predecessor connectivity + moved successor receptor view on rank 1 ONLY ->
    # MUST be rejected collectively on BOTH ranks before overlap/halo exchange!
    rejected = False
    try:
        prepare_owner_local_finite_volume_overset(
            candidate,
            {
                "donor": d_part.carrier,
                "receptor": r_moved_part.carrier if rank == 1 else r_part.carrier,
            },
            "donor",
            "receptor",
            group,
            component_names=("rho",),
            field_name="state",
            axis_name="fv_stale_view_fv",
        )
    except ValueError:
        rejected = True
    return {"rank": rank, "rejected": rejected}


def test_owner_local_fv_overset_rejects_mismatched_view_revision_collectively(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 2, "_worker_fv_overset_stale_view")
    assert all(row["rejected"] for row in results)


# ---------------------------------------------------------------------------
# OversetCoupling.from_field_query binds query coordinates & donor support
# ---------------------------------------------------------------------------


def test_overset_coupling_from_field_query_verifies_order_and_support() -> None:
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 2, 2)
    rec_pts = np.asarray(((0.3, 0.4), (1.3, 1.4), (0.3, 1.4)), dtype=np.float64)
    rec_tris = np.asarray(((0, 1, 2),), dtype=np.int64)
    donor = _certified_triangle_part("donor", donor_pts, donor_tris)
    receptor = _certified_triangle_part("receptor", rec_pts, rec_tris)
    donor_res = _cell_result(donor)
    disc = FiniteElementPlan(
        donor_res.mesh,
        FiniteElementFieldSpec("u", lagrange_element("triangle", 1)),
        coordinate_spec=donor_res.geometry,
    ).prepare()
    recon = prepare_finite_element_field_reconstruction(disc, "u")
    all_donor_ids = np.asarray(donor_res.mesh.blocks[0].global_ids, dtype=np.int64)
    source_scope = donor.scope(2, all_donor_ids)
    target_scope = receptor.scope(0, np.asarray((0, 1), dtype=np.int64))
    canonical_pts = np.asarray(receptor.point_coordinates(target_scope), dtype=np.float64)
    reversed_query = recon.prepare_query(canonical_pts[::-1])
    with pytest.raises(ValueError, match="canonical receptor order"):
        OversetCoupling.from_field_query(
            donor, receptor, source_scope, target_scope, reversed_query
        )
    # Also reject a query whose donor support scope excludes the containing cells!
    narrow_scope = donor.scope(2, np.asarray((all_donor_ids[-1],), dtype=np.int64))
    canonical_query = recon.prepare_query(canonical_pts)
    with pytest.raises(ValueError, match="declared donor scope"):
        OversetCoupling.from_field_query(
            donor, receptor, narrow_scope, target_scope, canonical_query
        )
    # Also reject a query built on a different donor geometry revision!
    moved_donor = _certified_triangle_part(
        "donor",
        donor_pts + np.asarray((0.1, 0.0), dtype=np.float64),
        donor_tris,
        numeric_version="donor-moved",
    )
    with pytest.raises(ValueError, match="declared donor mesh"):
        OversetCoupling.from_field_query(
            moved_donor,
            receptor,
            moved_donor.scope(2, all_donor_ids),
            target_scope,
            canonical_query,
        )
    # Canonical order with valid donor support succeeds and transfers accurately.
    coupling = OversetCoupling.from_field_query(
        donor, receptor, source_scope, target_scope, canonical_query
    )
    dof_coords = np.asarray(disc.dof_maps[0].dof_coordinates, dtype=np.float64)
    coeffs = jnp.asarray(2.0 * dof_coords[:, 0] - 5.0 * dof_coords[:, 1] + 1.0)
    transferred = np.asarray(coupling.transfer(coeffs), dtype=np.float64)
    expected = 2.0 * canonical_pts[:, 0] - 5.0 * canonical_pts[:, 1] + 1.0
    np.testing.assert_allclose(transferred, expected, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Serial PreparedOversetFieldTransfer verifies semantic field_name
# ---------------------------------------------------------------------------


def test_serial_field_transfer_rejects_mismatched_semantic_field_name() -> None:
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 1, 1)
    rec_pts, rec_tris = _grid_triangles(0.3, 0.3, 0.8, 0.8, 1, 1)
    donor = _certified_triangle_part("donor", donor_pts, donor_tris)
    receptor = _certified_triangle_part("receptor", rec_pts, rec_tris)
    connectivity = prepare_overset_connectivity(
        MeshAssembly((donor, receptor)),
        (
            OversetPartSpec("donor"),
            OversetPartSpec(
                "receptor", boundary=receptor.scope(1, _boundary_facet_ids(receptor))
            ),
        ),
        policy=OversetPolicy(fringe_layers=1),
    )
    donor_res = _cell_result(donor)
    disc = FiniteElementPlan(
        donor_res.mesh,
        FiniteElementFieldSpec("pressure", lagrange_element("triangle", 1)),
        coordinate_spec=donor_res.geometry,
    ).prepare()
    pressure_recon = prepare_finite_element_field_reconstruction(disc, "pressure")
    with pytest.raises(ValueError, match="different field identity"):
        prepare_overset_field_transfer(
            connectivity, {"donor": pressure_recon}, "temperature"
        )
    ok = prepare_overset_field_transfer(
        connectivity, {"donor": pressure_recon}, "pressure"
    )
    assert ok.field_name == "pressure"


# ---------------------------------------------------------------------------
# Zero-resident owner stays in collective protocol (no local raise/deadlock)
# ---------------------------------------------------------------------------


def _worker_zero_resident_owner() -> dict[str, Any]:
    group, rank = _group_from_runtime("overset-zero-resident")
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 3, 3)
    rec_pts, rec_tris = _grid_triangles(0.55, 0.55, 1.35, 1.35, 2, 2)
    donor_serial = _certified_triangle_part("donor", donor_pts, donor_tris)
    rec_serial = _certified_triangle_part("receptor", rec_pts, rec_tris)
    # Distribute donor across all 3 ranks, and receptor ONLY across ranks 0 & 1 so
    # rank 2 is a valid zero-resident owner of `receptor`!
    d_owners = np.arange(donor_tris.shape[0], dtype=np.int32) % 3
    r_owners = np.arange(rec_tris.shape[0], dtype=np.int32) % 2
    d_part, d_man = _sharded_part_from_owners(
        donor_serial, d_owners, group, rank, part_count=3, axis_name="zero_resident_d"
    )
    r_part, r_man = _sharded_part_from_owners(
        rec_serial, r_owners, group, rank, part_count=2, axis_name="zero_resident_r"
    )
    assembly = MeshAssembly(
        (d_part, r_part), global_parts=(d_man, r_man), local_rank=rank
    )
    assert isinstance(d_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_part.carrier, OwnerLocalCellGeometry)
    if rank == 2:
        assert r_part.carrier.reconstruct_local_geometry() == (None, None)
    r_bdy = _owned_boundary_facet_ids(r_part.carrier)
    specs = (
        OversetPartSpec("donor", owner_rank=0),
        OversetPartSpec(
            "receptor",
            boundary=r_part.scope(1, r_bdy) if r_bdy.size else None,
            owner_rank=1,
        ),
    )
    prepared = prepare_overset_connectivity(
        assembly,
        specs,
        policy=OversetPolicy(fringe_layers=1),
        execution_group=group,
        axis_name="zero_resident_init",
    )
    field_spec = FiniteElementFieldSpec("u", lagrange_element("triangle", 1))
    plans: dict[str, FiniteElementPlan] = {}
    discs: dict[str, FiniteElementDiscretization] = {}
    recons: dict[str, Any] = {}
    coeff_ids: dict[str, np.ndarray] = {}
    for p in (d_part, r_part):
        assert isinstance(p.carrier, OwnerLocalCellGeometry)
        view = p.carrier
        mesh, geom = view.reconstruct_local_geometry()
        if mesh is None:
            mesh = CellMesh.empty_local(
                EmptyLocalCellMeshAuthority(
                    view.source_topology_id,
                    view.source_geometry_id,
                    view.distribution_id,
                    group.spec.group_id,
                    rank,
                    view.owner_directory_data.part_count,
                    f"{p.name}-triangles",
                    "triangle",
                    view.topological_dimension,
                    np.asarray(view.coordinates).shape[1],
                )
            )
            plan = FiniteElementPlan(mesh, field_spec)
        else:
            assert geom is not None
            plan = FiniteElementPlan(mesh, field_spec, coordinate_spec=geom)
        disc = plan.prepare()
        plans[p.name] = plan
        discs[p.name] = disc
        if np.asarray(view.cell_ids).size > 0:
            recons[p.name] = _owner_local_reconstruction(view, disc, "u")
            coeff_ids[p.name] = _owner_local_coefficient_ids(disc, "u")
    previous = (
        prepare_overset_field_transfer(prepared, recons, "u")
        .prepare_owner_local_exchange(
            coeff_ids,
            group,
            {"donor": d_part.carrier, "receptor": r_part.carrier},
            axis_name="zero_resident_init_exch",
        )
        .connectivity
    )
    entries = list(previous.composition_entries())
    part_entries = {e.entry_id: e for e in entries}
    for name, disc in discs.items():
        fe_entry = CompositionEntry(
            disc,
            entry_id=f"fe:{name}",
            role="discretization",
            owner_id="zero-resident-owner",
            structure_id=disc.dof_maps[0].dof_map_id,
            revision_id=disc.prepared_id,
            semantics_id=f"space:{name}",
            dependencies=(part_entries[f"overset:part:{name}"].binding("revision"),),
        )
        state = jnp.zeros((disc.dof_maps[0].global_dof_count,), dtype=jnp.float64)
        state_entry = CompositionEntry(
            state,
            entry_id=f"poisson:{name}",
            role="physical-state",
            owner_id="zero-resident-owner",
            structure_id=fe_entry.structure_id,
            revision_id=f"state:{name}:0",
            semantics_id="potential",
            dependencies=(fe_entry.binding("revision"),),
        )
        entries.extend((fe_entry, state_entry))
    composition = Composition(entries, boundary_id="b0")

    # Advance only `donor` (resident on all 3 ranks); `receptor` stays fixed with rank 2 empty!
    d_view = d_part.carrier
    d_coords = np.asarray(d_view.coordinates, dtype=np.float64).copy()
    moved = np.all(np.isclose(d_coords, (2.0 / 3.0, 2.0 / 3.0), atol=1e-12), axis=1)
    d_coords[moved] += np.asarray((0.01, 0.0), dtype=np.float64)
    donor_adv = advance_owner_local_mesh_motion(
        d_view,
        d_coords,
        group,
        boundary_residual=0.0,
        fixed_vertices=~moved,
        driver_id="zero-resident-donor",
        axis_name="zero_resident_motion_donor",
    )
    assert donor_adv.accepted and donor_adv.local_result is not None
    moved_donor = MeshPart(
        "donor", donor_adv.local_result, coordinate_contract=d_part.coordinate_contract
    )
    advances = {"donor": donor_adv}
    successor_assembly = MeshAssembly(
        (moved_donor, r_part),
        global_parts=(
            MeshPartManifest.from_part(moved_donor),
            MeshPartManifest.from_part(r_part),
        ),
        local_rank=rank,
    )
    # 1) Preflight error on zero-resident rank 2 ONLY must fail ALL 3 ranks collectively (no deadlock!).
    bad_plans = dict(plans)
    if rank == 2:
        wrong_mesh = CellMesh.empty_local(
            EmptyLocalCellMeshAuthority(
                r_part.carrier.source_topology_id,
                r_part.carrier.source_geometry_id,
                r_part.carrier.distribution_id,
                group.spec.group_id,
                rank,
                r_part.carrier.owner_directory_data.part_count,
                "wrong-block",
                "triangle",
                2,
                2,
            )
        )
        bad_plans["receptor"] = FiniteElementPlan(wrong_mesh, field_spec)
    collective_preflight_rejected = False
    try:
        prepare_moving_overset_poisson_update(
            composition,
            previous,
            advances,
            bad_plans,
            "u",
            execution_group=group,
            successor_assembly=successor_assembly,
        )
    except ValueError:
        collective_preflight_rejected = True

    # 2) Valid zero-resident owner passes preflight and enters collective moved_from_advances
    # without raising locally or deadlocking; completes full e2e when meshcore is available.
    e2e_ok: bool | None = None
    entered_collective_ok = False
    try:
        update = prepare_moving_overset_poisson_update(
            composition,
            previous,
            advances,
            plans,
            "u",
            execution_group=group,
            successor_assembly=successor_assembly,
        )
        entered_collective_ok = True
        receipt = update.commit(accepted_boundary=True)
        e2e_ok = bool(update.accepted and receipt.published)
    except (MeshcoreUnavailableError, ValueError) as err:
        if (
            meshcore_available()
            or "meshcore library is unavailable" not in str(err).lower()
        ):
            raise
        # Preflight, moved_from_advances, and owner-local field exchange all succeeded across
        # all 3 ranks (including zero-resident rank 2) before conservative remap needed meshcore.
        entered_collective_ok = True
    return {
        "rank": rank,
        "collective_preflight_rejected": collective_preflight_rejected,
        "entered_collective_ok": entered_collective_ok,
        "e2e_ok": e2e_ok,
    }


def test_moving_overset_poisson_keeps_zero_resident_owner_collective(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 3, "_worker_zero_resident_owner")
    assert all(row["collective_preflight_rejected"] for row in results)
    assert all(row["entered_collective_ok"] for row in results)
    if meshcore_available():
        assert all(row["e2e_ok"] is True for row in results)


# ---------------------------------------------------------------------------
# Collective packed scalar dtype agreement (complex donor + empty owner)
# ---------------------------------------------------------------------------


def _worker_complex_dtype_exchange() -> dict[str, Any]:
    group, rank = _group_from_runtime("overset-complex-dtype")
    donor_pts, donor_tris = _grid_triangles(0.0, 0.0, 2.0, 2.0, 2, 2)
    rec_pts, rec_tris = _grid_triangles(0.4, 0.4, 1.4, 1.4, 1, 1)
    donor_serial = _certified_triangle_part("donor", donor_pts, donor_tris)
    search_serial = _certified_triangle_part("search-only", donor_pts, donor_tris)
    rec_serial = _certified_triangle_part("receptor", rec_pts, rec_tris)
    # Donor owned solely by rank 0; search-only owned by rank 2; receptor owned by rank 1.
    d_part, d_man = _single_owner_sharded_part(
        donor_serial, 0, group, rank, axis_name="complex_dtype_d"
    )
    s_part, s_man = _single_owner_sharded_part(
        search_serial, 2, group, rank, axis_name="complex_dtype_s"
    )
    r_part, r_man = _single_owner_sharded_part(
        rec_serial, 1, group, rank, axis_name="complex_dtype_r"
    )
    assembly = MeshAssembly(
        (d_part, s_part, r_part),
        global_parts=(d_man, s_man, r_man),
        local_rank=rank,
    )
    assert isinstance(d_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(s_part.carrier, OwnerLocalCellGeometry)
    assert isinstance(r_part.carrier, OwnerLocalCellGeometry)
    r_bdy = _owned_boundary_facet_ids(r_part.carrier)
    specs = (
        OversetPartSpec("donor", priority=2, owner_rank=0),
        OversetPartSpec("search-only", priority=1, owner_rank=2),
        OversetPartSpec(
            "receptor",
            boundary=r_part.scope(1, r_bdy) if r_bdy.size else None,
            owner_rank=1,
        ),
    )
    candidate = prepare_overset_connectivity(
        assembly,
        specs,
        policy=OversetPolicy(fringe_layers=1, donor_priority="part-priority"),
        execution_group=group,
        axis_name="complex_dtype_conn",
    )
    local_recons: dict[str, Any] = {}
    coeff_ids: dict[str, np.ndarray] = {}
    if rank == 0:
        d_block = d_part.carrier.blocks[0]
        local_recons["donor"] = prepare_owner_local_finite_volume_field_reconstruction(
            d_part.carrier, d_block.name, "u"
        )
        coeff_ids["donor"] = np.asarray(d_block.cell_ids, dtype=np.int64)
    transfer = prepare_overset_field_transfer(candidate, local_recons, "u")
    exchange = transfer.prepare_owner_local_exchange(
        coeff_ids,
        group,
        {
            "donor": d_part.carrier,
            "search-only": s_part.carrier,
            "receptor": r_part.carrier,
        },
        axis_name="complex_dtype_exch",
    )
    # Rank 0 supplies complex128 donor values; ranks 1 & 2 pass empty {} mapping!
    donor_inputs: dict[str, Array] = {}
    if rank == 0:
        shape = exchange.donor_layouts[0][1]
        donor_inputs["donor"] = jnp.full(shape, 1.5 + 2.25j, dtype=jnp.complex128)
    received = exchange.apply(donor_inputs)
    # Also test complex transpose!
    cotangents: dict[str, Array] = {}
    if rank == 1:
        shape = exchange.receptor_layouts[0][1]
        cotangents["receptor"] = jnp.full(shape, 2.0 - 0.5j, dtype=jnp.complex128)
    scattered = exchange.transpose(cotangents)
    # Also test collective failure synchronization on a bad pack on rank 2!
    pack_failed_collectively = False
    try:
        bad_input: dict[str, Array] = (
            {"unexpected": jnp.zeros((1,), dtype=jnp.float64)}
            if rank == 2
            else donor_inputs
        )
        exchange.apply(bad_input)
    except ValueError:
        pack_failed_collectively = True
    rec_real: list[float] = []
    rec_imag: list[float] = []
    rec_dtype = ""
    if "receptor" in received:
        arr = np.asarray(received["receptor"])
        rec_dtype = str(arr.dtype)
        rec_real = arr.real.reshape(-1).tolist()
        rec_imag = arr.imag.reshape(-1).tolist()
    scat_dtype = ""
    if "donor" in scattered:
        scat_dtype = str(np.asarray(scattered["donor"]).dtype)
    return {
        "rank": rank,
        "rec_dtype": rec_dtype,
        "rec_real": rec_real,
        "rec_imag": rec_imag,
        "scat_dtype": scat_dtype,
        "pack_failed_collectively": pack_failed_collectively,
    }


def test_owner_local_exchange_agrees_on_complex_dtype_across_empty_owners(
    tmp_path: Path,
) -> None:
    results = _run_multiprocess(tmp_path, 3, "_worker_complex_dtype_exchange")
    by_rank = {row["rank"]: row for row in results}
    assert by_rank[1]["rec_dtype"] == "complex128"
    assert len(by_rank[1]["rec_real"]) > 0
    np.testing.assert_allclose(by_rank[1]["rec_real"], 1.5, atol=1e-14)
    np.testing.assert_allclose(by_rank[1]["rec_imag"], 2.25, atol=1e-14)
    assert by_rank[0]["scat_dtype"] == "complex128"
    assert all(row["pack_failed_collectively"] for row in results)


# ---------------------------------------------------------------------------
# _periodic_geometry_after_reorder handles lifted-bound exact PLC source map
# ---------------------------------------------------------------------------


def test_periodic_canonicalization_preserves_lifted_bound_exact_plc_geometry() -> None:
    # 2x2 periodic unit square split into 2 unsorted blocks ("zeta", "alpha").
    coords = np.asarray(
        (
            (0.0, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (0.0, 0.5),
            (0.5, 0.5),
            (1.0, 0.5),
            (0.0, 1.0),
            (0.5, 1.0),
            (1.0, 1.0),
        ),
        dtype=np.float64,
    )
    tris = np.asarray(
        (
            (0, 1, 4),
            (0, 4, 3),
            (1, 2, 5),
            (1, 5, 4),
            (3, 4, 7),
            (3, 7, 6),
            (4, 5, 8),
            (4, 8, 7),
        ),
        dtype=np.int64,
    )
    vertex_ids = np.arange(10, 19, dtype=np.int64)
    # Intentionally unsorted block names ("zeta" before "alpha") and reversed cell IDs.
    blocks = (
        CellBlock(
            "zeta",
            "triangle",
            tris[::2][::-1],
            global_ids=np.asarray((60, 40, 20, 0), dtype=np.int64),
        ),
        CellBlock(
            "alpha",
            "triangle",
            tris[1::2][::-1],
            global_ids=np.asarray((70, 50, 30, 10), dtype=np.int64),
        ),
    )
    lifted = CellMesh(coords, blocks, vertex_global_ids=vertex_ids)
    exact_rows = tuple(
        tuple(Fraction.from_float(float(v)) for v in row) for row in coords
    )
    plc_source = ExactPlcCellGeometrySource(
        "periodic-exact-plc",
        lifted.mesh_id,
        vertex_ids,
        exact_rows,
        vertex_source_entity_ids=(None,) * vertex_ids.size,
        vertex_occurrence_paths=((),) * vertex_ids.size,
    )
    base_geom = CellGeometrySpec.affine(lifted)
    elements, routes, _ = base_geom.resolve(lifted)
    actual_geometry = CellGeometrySpec(
        {b.name: el for b, el in zip(lifted.blocks, elements, strict=True)},
        {b.name: rt for b, rt in zip(lifted.blocks, routes, strict=True)},
        coords,
        source_map=plc_source,
        source_mesh=lifted,
    )
    # Periodic representatives: wrap x=1 -> x=0 (shift +1,0) and y=1 -> y=0 (shift 0,+1).
    reps = np.asarray((0, 1, 0, 3, 4, 3, 0, 1, 0), dtype=np.int32)
    shifts = np.asarray(
        (
            (0, 0),
            (0, 0),
            (1, 0),
            (0, 0),
            (0, 0),
            (1, 0),
            (0, 1),
            (0, 1),
            (1, 1),
        ),
        dtype=np.int32,
    )
    cell = PeriodicCell(np.eye(2, dtype=np.float64))
    periodic_topo = PeriodicMeshTopology(
        lifted,
        cell,
        reps,
        shifts,
        actual_geometry=actual_geometry,
    )
    source = CellMesh(
        coords,
        blocks,
        vertex_global_ids=vertex_ids,
        periodic_topology=periodic_topo,
    )
    # Previously raised ValueError("Coordinate source map is bound to a different mesh epoch.")!
    canonical = phx.meshing.canonicalize_cell_mesh(source)
    assert tuple(b.name for b in canonical.blocks) == ("alpha", "zeta")
    target_topo = canonical.periodic_topology
    assert target_topo is not None
    assert target_topo._actual_geometry is not None
    assert isinstance(target_topo._actual_geometry.source_map, ExactPlcCellGeometrySource)
    np.testing.assert_array_equal(
        np.asarray(target_topo._actual_geometry.coordinates),
        np.asarray(canonical.coordinates),
    )


# ---------------------------------------------------------------------------
# FiniteElementDistributedPhasePlan publishes authored facet_global_ids
# ---------------------------------------------------------------------------


def test_fe_distributed_phase_plan_publishes_authored_facet_global_ids() -> None:
    # 3 triangles forming a fan/strip with 2 shared interior edges.
    pts = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (2.0, 0.0)), dtype=np.float64
    )
    tris_a = np.asarray(((0, 1, 2), (0, 2, 3), (1, 4, 2)), dtype=np.int64)
    probe_a = CellMesh(pts, (CellBlock("tris", "triangle", tris_a),))
    # Assign nonsequential authored edge IDs to all edges, keyed by sorted vertex pair.
    assert isinstance(probe_a.connectivity, PolygonalConnectivity)
    edges_a = np.asarray(probe_a.connectivity.edges, dtype=np.int64)
    authored_by_pair: dict[tuple[int, int], int] = {}
    for row, (u, v) in enumerate(edges_a.tolist()):
        key = (min(u, v), max(u, v))
        # Put nonsequential IDs on the two interior edges (0,2) and (1,2) in reverse order!
        if key == (0, 2):
            authored_by_pair[key] = 905
        elif key == (1, 2):
            authored_by_pair[key] = 407
        else:
            authored_by_pair[key] = 100 + 10 * row

    def build_plan(
        coords: np.ndarray,
        v_ids: np.ndarray,
        tris: np.ndarray,
        cell_ids: np.ndarray,
        owners: np.ndarray,
    ) -> FiniteElementDistributedPhasePlan:
        probe = CellMesh(
            coords,
            (CellBlock("tris", "triangle", tris, global_ids=cell_ids),),
            vertex_global_ids=v_ids,
        )
        assert isinstance(probe.connectivity, PolygonalConnectivity)
        edge_rows = np.asarray(probe.connectivity.edges, dtype=np.int64)
        edge_ids = np.asarray(
            [
                authored_by_pair[
                    (
                        min(int(v_ids[int(u)]), int(v_ids[int(v)])),
                        max(int(v_ids[int(u)]), int(v_ids[int(v)])),
                    )
                ]
                for u, v in edge_rows
            ],
            dtype=np.int64,
        )
        mesh = CellMesh(
            coords,
            (CellBlock("tris", "triangle", tris, global_ids=cell_ids),),
            vertex_global_ids=v_ids,
            entity_global_ids={1: edge_ids},
        )
        cert = phx.meshing.certify_cell_mesh(mesh, phx.SpatialCoordinateContract.si())
        disc = FiniteElementPlan(
            cert.mesh, FiniteElementFieldSpec("u", lagrange_element("triangle", 1))
        ).prepare()
        part = MeshPart("strip", cert)
        dist = MeshDistribution(part, phx.discretization.CellPartition(owners, 2))
        return dist.lower_finite_element(part, disc)

    v_ids_a = np.arange(pts.shape[0], dtype=np.int64)
    plan_a = build_plan(
        pts,
        v_ids_a,
        tris_a,
        np.asarray((10, 20, 30), dtype=np.int64),
        np.asarray((0, 1, 1), dtype=np.int32),
    )
    # Reverse vertex storage order (changing internal edge traversal indices) while preserving
    # exact same global vertex IDs, cell IDs, and authored facet global IDs!
    n_verts = pts.shape[0]
    plan_b = build_plan(
        pts[::-1],
        v_ids_a[::-1],
        (n_verts - 1) - tris_a,
        np.asarray((10, 20, 30), dtype=np.int64),
        np.asarray((0, 1, 1), dtype=np.int32),
    )
    ids_a = np.asarray(plan_a.facet_ownership.facet_global_ids, dtype=np.int64)
    ids_b = np.asarray(plan_b.facet_ownership.facet_global_ids, dtype=np.int64)
    assert set(ids_a.tolist()) == {407, 905}
    assert set(ids_b.tolist()) == {407, 905}
    # Reduction order sorts by authored facet ID identically across storage reorder!
    ordered_a = ids_a[np.asarray(plan_a.facet_ownership.reduction_order, dtype=np.int64)]
    ordered_b = ids_b[np.asarray(plan_b.facet_ownership.reduction_order, dtype=np.int64)]
    np.testing.assert_array_equal(ordered_a, np.asarray((407, 905), dtype=np.int64))
    np.testing.assert_array_equal(ordered_b, np.asarray((407, 905), dtype=np.int64))


# ---------------------------------------------------------------------------
# FiniteElementHaloPlan._replace_group_values overwrites replicas directly
# ---------------------------------------------------------------------------


def test_fe_halo_plan_overwrites_large_and_nan_ghosts_without_padding_corruption() -> (
    None
):
    # Group 0 has 3 replicas (slots 0, 1, 2); Group 1 has 2 replicas (slots 3, 4) + 1 padded slot.
    # Slot 0 is an active real slot, so padding in Group 1 MUST NOT overwrite slot 0!
    plan = FiniteElementHaloPlan(
        np.asarray(((0, 1, 2), (3, 4, -1)), dtype=np.int32),
        valid=np.asarray(((True, True, True), (True, True, False)), dtype=np.bool_),
        owner_columns=np.asarray((0, 0), dtype=np.int32),
    )
    stale_large = jnp.asarray(
        (1.0, float(2**60), np.nan, 7.0, float(2**60)), dtype=jnp.float64
    )
    updated = np.asarray(
        eqx.filter_jit(plan.update_replicas)(stale_large), dtype=np.float64
    )
    np.testing.assert_array_equal(
        updated, np.asarray((1.0, 1.0, 1.0, 7.0, 7.0), dtype=np.float64)
    )
    # Also verify non-group slots are untouched and pullback clears stale ghosts cleanly.
    pullback_in = jnp.asarray((2.0, 3.0, 5.0, 11.0, 13.0), dtype=jnp.float64)
    pulled = np.asarray(
        eqx.filter_jit(plan.update_pullback)(pullback_in), dtype=np.float64
    )
    np.testing.assert_array_equal(
        pulled, np.asarray((10.0, 0.0, 0.0, 24.0, 0.0), dtype=np.float64)
    )


# ---------------------------------------------------------------------------
# UnstructuredOversetPlan.conservation_defect distinguishes routed vs native
# ---------------------------------------------------------------------------


def test_unstructured_overset_conservation_defect_separates_routed_and_native() -> None:
    # Two rectangles with distinct areas: cell 0 has area 1.0, cell 1 has area 2.0.
    vertices = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (3.0, 0.0), (0.0, 1.0), (1.0, 1.0), (3.0, 1.0)),
        dtype=np.float64,
    )
    quads = np.asarray(((0, 1, 4, 3), (1, 2, 5, 4)), dtype=np.int64)
    donor = UnstructuredFiniteVolumePlan(vertices, quadrilaterals=quads).prepare()
    receptor = UnstructuredFiniteVolumePlan(vertices, quadrilaterals=quads).prepare()
    # ALL cells are receptors, listed in permuted route order (1, 0)!
    plan = UnstructuredOversetPlan(
        donor,
        receptor,
        np.asarray((1, 0), dtype=np.int32),
        np.asarray((0, 1, 2), dtype=np.int32),
        np.asarray((1, 0), dtype=np.int32),
        np.asarray((2.0, 1.0), dtype=np.float64),
    )
    donor_averages = jnp.asarray((1.0, 3.0), dtype=jnp.float64)
    remapped_routed = plan.remap_to_receptors(donor_averages)
    np.testing.assert_allclose(remapped_routed, (3.0, 1.0), atol=1e-14)
    # Routed layout (default) computes exact zero defect (content 3*2 + 1*1 = 7)!
    np.testing.assert_allclose(
        plan.conservation_defect(donor_averages, remapped_routed),
        0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        plan.conservation_defect(
            donor_averages, remapped_routed, receptor_layout="routed"
        ),
        0.0,
        atol=1e-14,
    )
    # Full native-order output from apply() requires receptor_layout="native".
    applied_native = plan.apply(jnp.zeros((2,), dtype=jnp.float64), donor_averages)
    np.testing.assert_allclose(applied_native, (1.0, 3.0), atol=1e-14)
    np.testing.assert_allclose(
        plan.conservation_defect(
            donor_averages, applied_native, receptor_layout="native"
        ),
        0.0,
        atol=1e-14,
    )
    # Passing native order as routed detects the exact mismatch (content 5 - 7 = -2).
    np.testing.assert_allclose(
        plan.conservation_defect(
            donor_averages, applied_native, receptor_layout="routed"
        ),
        -2.0,
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="receptor_layout"):
        plan.conservation_defect(
            donor_averages,
            remapped_routed,
            receptor_layout="unknown",  # ty: ignore[invalid-argument-type]
        )


# ---------------------------------------------------------------------------
# solve_composite_poisson binds cut partition to current FE geometry
# ---------------------------------------------------------------------------


def _fe_part_and_space(
    name: str,
    bounds: tuple[float, float, float, float],
    /,
    *,
    reverse_cells: bool = False,
) -> tuple[tuple[str, np.ndarray, np.ndarray], FiniteElementDiscretization]:
    x0, y0, x1, y1 = bounds
    points = np.asarray(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=np.float64)
    triangles = np.asarray(
        (((0, 2, 3), (0, 1, 2)) if reverse_cells else ((0, 1, 2), (0, 2, 3))),
        dtype=np.int64,
    )
    mesh = CellMesh(
        points, (CellBlock(name, "triangle", triangles),), numeric_version=name
    )
    disc = FiniteElementPlan(
        mesh,
        FiniteElementFieldSpec("u", lagrange_element("triangle", 1)),
    ).prepare()
    return (name, points, triangles), disc


def test_solve_composite_poisson_rejects_stale_or_reordered_partition_geometry() -> None:
    patch, patch_disc = _fe_part_and_space("patch", (0.25, 0.2, 0.75, 0.8))
    bg, bg_disc = _fe_part_and_space("background", (0.0, 0.0, 1.0, 1.0))
    partition = partition_overset_triangles((patch, bg), ())

    def affine(points: Array) -> Array:
        return 1.0 + points[:, 0] - 2.0 * points[:, 1]

    # 1) Valid matching spaces succeed.
    result = solve_composite_poisson(
        partition,
        {"patch": patch_disc, "background": bg_disc},
        "u",
        affine,
        solve_tolerance=1e-8,
    )
    assert result.linear_residual < 1e-8

    # 2) Translated patch FE space (same (part_name, cell_index) keys!) MUST fail!
    _, moved_patch_disc = _fe_part_and_space("patch", (0.35, 0.2, 0.85, 0.8))
    with pytest.raises(ValueError, match="Partition"):
        solve_composite_poisson(
            partition,
            {"patch": moved_patch_disc, "background": bg_disc},
            "u",
            affine,
            solve_tolerance=1e-8,
        )

    # 3) Swapped cell order inside patch (same keys & identical triangle areas!) MUST fail!
    _, reordered_patch_disc = _fe_part_and_space(
        "patch", (0.25, 0.2, 0.75, 0.8), reverse_cells=True
    )
    with pytest.raises(ValueError, match="Partition"):
        solve_composite_poisson(
            partition,
            {"patch": reordered_patch_disc, "background": bg_disc},
            "u",
            affine,
            solve_tolerance=1e-8,
        )

    # 4) Completely covered part translated out from under higher-priority part MUST fail!
    first, first_disc = _fe_part_and_space("first", (0.0, 0.0, 1.0, 1.0))
    hidden, _ = _fe_part_and_space("hidden", (0.0, 0.0, 1.0, 1.0))
    covered_partition = partition_overset_triangles((first, hidden), ())
    _, moved_hidden_disc = _fe_part_and_space("hidden", (0.5, 0.0, 1.5, 1.0))
    with pytest.raises(ValueError, match="covered"):
        solve_composite_poisson(
            covered_partition,
            {"first": first_disc, "hidden": moved_hidden_disc},
            "u",
            affine,
            solve_tolerance=1e-8,
        )
