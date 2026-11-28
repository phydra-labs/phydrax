#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract tests for external meshing provider boundaries, sessions, limits, and validation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
import types
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._external_exchange import read_exchange, write_exchange
from phydrax._external_runtime import NativeWorkerCall, NativeWorkerPolicy
from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    lagrange_element,
)
from phydrax.discretization._cell_complex import PolyhedralConnectivity
from phydrax.discretization._periodic_cell import PeriodicCell
from phydrax.discretization._periodic_topology import PeriodicMeshTopology
from phydrax.discretization._surface_chart_records import (
    SurfaceChartWitness,
    SurfaceRootMeshCellBinding,
)
from phydrax.geometry._domain_boundary import MeshingDomainBoundarySource
from phydrax.geometry._mesh_certificates import (
    cell_geometry_id,
    MeshCertificateBinding,
)
from phydrax.geometry._meshing_domain import MeshingDomain
from phydrax.geometry._source_fidelity_certificate import SourceFidelityCertificate
from phydrax.geometry.brep import (
    brep_box,
    BRepTessellation,
    BRepTessellationPolicy,
)
from phydrax.geometry.brep._assembly import (
    BRepAssemblyDefinition,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from phydrax.geometry.brep._model import BRepGeometry, BRepModel
from phydrax.geometry.surface import (
    SurfaceInterface,
    SurfaceMetadata,
    SurfaceModel,
    SurfaceSelection,
)
from phydrax.interchange import AdapterStatus
from phydrax.meshing import (
    BackgroundMetricControl,
    BackgroundMetricMode,
    CellFamilyPolicy,
    CellMeshingResult,
    CellMeshingTarget,
    certify_cell_mesh,
    MeshAttribute,
    MeshAttributeRole,
    MeshingEntityKind,
    MeshingFailure,
    MeshingFailureCategory,
    MeshingScope,
    MeshLabel,
    MeshMetricField,
    MeshPatch,
    MeshQualityTarget,
    MeshZone,
    MeshZoneRole,
    MmgProvider,
    OmegaHOptions,
    OmegaHProvider,
    SizeControlStrength,
    SurfaceMeshingSpec,
    SurfaceReconstructionControl,
    SurfaceRemeshingSpec,
    UniformSizeControl,
    VolumeFillStrategy,
    VolumeMeshingSpec,
    VoroCrustOptions,
    VoroCrustProvider,
)
from phydrax.meshing._assembly import MeshAssembly, MeshPart
from phydrax.meshing.providers import (
    _ftetwild,
    _gmsh,
    _gmsh_evidence,
    _gmsh_execute,
    _gmsh_import,
    _manifold,
    _mmg,
    _omega_h,
    _tioga,
    _vorocrust,
)
from phydrax.meshing.providers._ftetwild import FTetWildOptions, FTetWildProvider
from phydrax.meshing.providers._gmsh import (
    GmshMeshingPlan,
    GmshProvider,
    GmshRemeshingPlan,
    GmshSession,
)
from phydrax.meshing.providers._gmsh_options import GmshOptions, GmshSurfaceAlgorithm
from phydrax.meshing.providers._tioga import (
    TiogaOptions,
    TiogaProvider,
    TiogaRegistration,
)


_DIGEST = "a" * 64
_SI = SpatialCoordinateContract.si()

posix_worker = pytest.mark.skipif(
    os.name != "posix", reason="Persistent native workers require a POSIX host."
)


def _write_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


def _part_mesh(part: MeshPart) -> CellMesh:
    carrier = part.carrier
    assert isinstance(carrier, CellMeshingResult)
    return carrier.mesh


def _unit_square_mesh() -> CellMesh:
    points = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64
    )
    triangles = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    return CellMesh.from_triangles(
        points,
        triangles,
        vertex_global_ids=np.asarray((10, 20, 30, 40), dtype=np.int64),
        cell_global_ids=np.asarray((100, 200), dtype=np.int64),
    )


def _mesh_scope(mesh: CellMesh, dimension: int, ids: np.ndarray) -> MeshingScope:
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        mesh.entity_set(dimension).entity_set_id,
        np.asarray(ids, dtype=np.int64),
    )


def _uniform_2d_metric(mesh: CellMesh, size: float = 0.5) -> MeshMetricField:
    ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    tensors = np.tile(np.eye(2, dtype=np.float64) / (size**2), (ids.size, 1, 1))
    return MeshMetricField(
        _mesh_scope(mesh, 0, ids[order]),
        tensors,
        minimum_size=size,
        maximum_size=size,
        maximum_anisotropy=1.0,
    )


def _unit_tet_surface(
    *,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cell_tags: tuple[str, ...] = (),
) -> SurfaceModel:
    offset = np.asarray(shift, dtype=np.float64)
    points = (
        np.asarray(
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            dtype=np.float64,
        )
        + offset
    )
    faces = np.asarray(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)), dtype=np.int32)
    return SurfaceModel.from_triangles(
        points,
        faces,
        SurfaceMetadata(
            source_id="unit-tet-surface",
            source_revision="rev-0",
            coordinate_contract=_SI,
            provenance=("provider-contract",),
            cell_tags=cell_tags,
        ),
    )


def _unit_cube_surface() -> SurfaceModel:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (3, 7, 6),
            (3, 6, 2),
            (0, 4, 7),
            (0, 7, 3),
            (1, 2, 6),
            (1, 6, 5),
        ),
        dtype=np.int32,
    )
    return SurfaceModel.from_triangles(
        points,
        faces,
        SurfaceMetadata(
            source_id="unit-cube-surface",
            source_revision="rev-0",
            coordinate_contract=_SI,
            provenance=("provider-contract",),
        ),
    )


def _hex_part(
    name: str,
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertex_base: int = 100,
    cell_base: int = 1000,
) -> MeshPart:
    corners = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    ) + np.asarray(origin, dtype=np.float64)
    cells = np.asarray(((0, 1, 2, 3, 4, 5, 6, 7),), dtype=np.int32)
    mesh = CellMesh(
        corners,
        (
            CellBlock(
                "hexes",
                "hexahedron",
                cells,
                global_ids=np.asarray((cell_base,), dtype=np.int64),
            ),
        ),
        vertex_global_ids=vertex_base + np.arange(8, dtype=np.int64),
    )
    return MeshPart(name, certify_cell_mesh(mesh, _SI))


def _periodic_tetra_source() -> CellMeshingResult:
    from itertools import permutations

    shape = 3
    vertex_rows = np.arange(shape**3, dtype=np.int64).reshape((shape,) * 3)
    lattice = np.stack(
        np.meshgrid(*(np.arange(shape) for _ in range(3)), indexing="ij"), axis=-1
    ).reshape((-1, 3))
    coordinates = lattice.astype(np.float64) / 2.0
    basis = np.eye(3, dtype=np.float64)
    indices = np.arange(shape, dtype=np.int64)
    representatives = vertex_rows[
        indices[:, None, None] % 2,
        indices[None, :, None] % 2,
        indices[None, None, :] % 2,
    ].reshape(-1)
    shifts = np.stack(
        np.meshgrid(*(indices // 2 for _ in range(3)), indexing="ij"), axis=-1
    ).reshape((-1, 3))
    tetrahedra: list[np.ndarray] = []
    for cube in np.ndindex((shape - 1,) * 3):
        for order in permutations(range(3)):
            point = np.asarray(cube, dtype=np.int64)
            path = [point.copy()]
            for axis in order:
                point = point.copy()
                point[axis] += 1
                path.append(point)
            tet = np.asarray([vertex_rows[tuple(row)] for row in path], dtype=np.int32)
            if np.linalg.det(coordinates[tet[1:]] - coordinates[tet[0]]) < 0.0:
                tet[[1, 2]] = tet[[2, 1]]
            tetrahedra.append(tet)
    vertex_ids = np.arange(shape**3, dtype=np.int64)
    block = CellBlock(
        "tetrahedra",
        "tetrahedron",
        np.asarray(tetrahedra, dtype=np.int32),
        global_ids=np.arange(3000, 3000 + len(tetrahedra), dtype=np.int64),
    )
    lifted = CellMesh(coordinates, (block,), vertex_global_ids=vertex_ids)
    descriptor = PeriodicMeshTopology(
        lifted,
        PeriodicCell(basis.T),
        representatives,
        shifts,
    )
    mesh = CellMesh(
        coordinates,
        (block,),
        vertex_global_ids=vertex_ids,
        periodic_topology=descriptor,
    )
    return certify_cell_mesh(mesh, _SI)


def _fake_omega_h_worker(tmp_path: Path, param_log: Path) -> Path:
    script = f"""#!{sys.executable}
import hashlib, json, os, sys
import numpy as np

PREFIX = "@phydrax-worker "
PARAM_LOG = {json.dumps(str(param_log))}
protocol = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def send(record):
    protocol.write(PREFIX + json.dumps(record, sort_keys=True, separators=(",", ":")) + "\\n")
    protocol.flush()


def write_arrays(directory, arrays, parts=()):
    records = []
    for name, value in sorted(arrays.items()):
        arr = np.ascontiguousarray(value)
        with open(os.path.join(directory, f"{{name}}.npy"), "wb") as stream:
            np.lib.format.write_array(stream, arr, version=(1, 0))
        records.append({{
            "dtype": arr.dtype.str,
            "name": name,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "shape": list(arr.shape),
        }})
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump({{"arrays": records, "parts": list(parts)}}, stream, sort_keys=True, separators=(",", ":"))


send({{
    "hello": {{
        "identity": {{
            "library": "Omega_h",
            "version": "10.0.0-fake",
            "commit": "fake-commit",
            "mpi": None,
            "operations": ["adapt"],
            "backends": ["serial"],
        }},
        "memory_enforcement": "peak-rss-audit",
        "ranks": 1,
    }},
    "ok": True,
}})

for line in sys.stdin:
    req = json.loads(line)
    seq = req["sequence"]
    if req["operation"] == "close":
        send({{"elapsed_seconds": 0.0, "ok": True, "peak_rss_bytes": 1, "result": {{}}, "sequence": seq}})
        break
    params = req["parameters"]
    with open(PARAM_LOG, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(params, sort_keys=True) + "\\n")
    for key in ("maximum_vertices", "maximum_cells", "maximum_connectivity_entries"):
        val = params.get(key)
        if type(val) is not int or val <= 0:
            send({{"error": f"missing or invalid {{key}}", "kind": "invalid_request", "ok": False, "peak_rss_bytes": 1, "sequence": seq}})
            break
    else:
        in_dir = req["input"]
        out_dir = req["output"]
        vids = np.load(os.path.join(in_dir, "vertex_global_ids.npy"))
        coords = np.load(os.path.join(in_dir, "coordinates.npy"))
        cells = np.load(os.path.join(in_dir, "cells.npy"))
        cids = np.load(os.path.join(in_dir, "cell_global_ids.npy"))
        ccls = np.load(os.path.join(in_dir, "cell_class_ids.npy"))
        metric = np.load(os.path.join(in_dir, "metric.npy"))
        fverts = np.load(os.path.join(in_dir, "facet_vertices.npy"))
        fcls = np.load(os.path.join(in_dir, "facet_class_ids.npy"))
        nv, nc, nf = vids.size, cids.size, fcls.size
        write_arrays(out_dir, {{
            "vertex_global_ids": vids.astype(np.int64),
            "coordinates": coords.astype(np.float64),
            "metric": metric.astype(np.float64),
            "vertex_owner_ranks": np.zeros(nv, dtype=np.int32),
            "vertex_owner_indices": np.arange(nv, dtype=np.int32),
            "cell_global_ids": cids.astype(np.int64),
            "cells": cells.astype(np.int32),
            "cell_class_ids": ccls.astype(np.int32),
            "cell_owner_ranks": np.zeros(nc, dtype=np.int32),
            "cell_owner_indices": np.arange(nc, dtype=np.int32),
            "facet_global_ids": np.arange(1, nf + 1, dtype=np.int64),
            "facet_vertices": fverts.astype(np.int32),
            "facet_class_ids": fcls.astype(np.int32),
            "facet_owner_ranks": np.zeros(nf, dtype=np.int32),
        }})
        adapt = dict(params["adapt"])
        if adapt["min_quality_allowed"] is None:
            adapt["min_quality_allowed"] = 0.2
        if adapt["min_quality_desired"] is None:
            adapt["min_quality_desired"] = 0.3
        echoed = {{
            **adapt,
            "feature_angle": params["feature_angle"],
            "gradation_rate": params["gradation_rate"],
            "maximum_iterations": params["maximum_iterations"],
        }}
        send({{
            "elapsed_seconds": 0.0,
            "ok": True,
            "peak_rss_bytes": 1024,
            "result": {{
                "cell_count": int(nc),
                "classification": {{"generated_facet_classes": 0}},
                "facet_count": int(nf),
                "fields": [],
                "iterations": 1,
                "maximum_length": 1.0,
                "maximum_quality": 0.9,
                "minimum_length": 0.5,
                "minimum_quality": 0.7,
                "options": echoed,
                "ranks": 1,
                "vertex_count": int(nv),
            }},
            "sequence": seq,
        }})
"""
    return _write_executable(tmp_path / "fake-omega-h-worker", script)


def _fake_tioga_worker(tmp_path: Path, param_log: Path) -> Path:
    script = f"""#!{sys.executable}
import hashlib, json, os, sys
import numpy as np

PREFIX = "@phydrax-worker "
PARAM_LOG = {json.dumps(str(param_log))}
protocol = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def send(record):
    protocol.write(PREFIX + json.dumps(record, sort_keys=True, separators=(",", ":")) + "\\n")
    protocol.flush()


def write_arrays(directory, arrays, parts=()):
    records = []
    for name, value in sorted(arrays.items()):
        arr = np.ascontiguousarray(value)
        with open(os.path.join(directory, f"{{name}}.npy"), "wb") as stream:
            np.lib.format.write_array(stream, arr, version=(1, 0))
        records.append({{
            "dtype": arr.dtype.str,
            "name": name,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "shape": list(arr.shape),
        }})
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump({{"arrays": records, "parts": list(parts)}}, stream, sort_keys=True, separators=(",", ":"))


send({{
    "hello": {{
        "identity": {{
            "provider": "tioga",
            "revision": "fake-tioga-r1",
            "node_global_ids": True,
            "operations": ["register", "move"],
        }},
        "memory_enforcement": "peak-rss-audit",
        "ranks": 1,
    }},
    "ok": True,
}})

resident = None
for line in sys.stdin:
    req = json.loads(line)
    seq = req["sequence"]
    op = req["operation"]
    if op == "close":
        send({{"elapsed_seconds": 0.0, "ok": True, "peak_rss_bytes": 1, "result": {{}}, "sequence": seq}})
        break
    params = req["parameters"]
    with open(PARAM_LOG, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({{"operation": op, "parameters": params}}, sort_keys=True) + "\\n")
    in_dir = req["input"]
    out_dir = req["output"]
    if op == "register":
        required = ("maximum_vertices", "maximum_cells", "maximum_connectivity_entries")
        if any(type(params.get(k)) is not int or params[k] <= 0 for k in required):
            send({{"error": "missing limit key", "kind": "invalid_request", "ok": False, "peak_rss_bytes": 1, "sequence": seq}})
            continue
        if not isinstance(params.get("session_id"), str) or not params["session_id"]:
            send({{"error": "missing session_id", "kind": "invalid_request", "ok": False, "peak_rss_bytes": 1, "sequence": seq}})
            continue
        node_counts = np.load(os.path.join(in_dir, "part_nodes.npy"))
        cell_counts = np.load(os.path.join(in_dir, "part_cells.npy"))
        resident = {{
            "registration": 1,
            "state": seq,
            "session_id": params["session_id"],
            "n_parts": int(node_counts.size),
            "total_nodes": int(np.sum(node_counts)),
            "total_cells": int(np.sum(cell_counts)),
        }}
    elif op == "move":
        if (
            resident is None
            or params.get("session_id") != resident["session_id"]
            or params.get("registration") != resident["registration"]
            or params.get("state") != resident["state"]
        ):
            send({{"error": "stale session or registration", "kind": "invalid_request", "ok": False, "peak_rss_bytes": 1, "sequence": seq}})
            continue
        resident["state"] = seq
    else:
        send({{"error": "unsupported", "kind": "unsupported", "ok": False, "peak_rss_bytes": 1, "sequence": seq}})
        continue
    part_dir = os.path.join(out_dir, "rank-0")
    os.makedirs(part_dir, exist_ok=True)
    write_arrays(part_dir, {{
        "parts": np.arange(resident["n_parts"], dtype=np.int64),
        "node_iblank": np.ones(resident["total_nodes"], dtype=np.int32),
        "cell_iblank": np.ones(resident["total_cells"], dtype=np.int32),
        "donor_parts": np.zeros(0, dtype=np.int64),
        "receptor_parts": np.zeros(0, dtype=np.int64),
        "receptor_nodes": np.zeros(0, dtype=np.int64),
        "donor_cells": np.zeros(0, dtype=np.int64),
        "stencil_offsets": np.zeros(1, dtype=np.int64),
        "stencil_nodes": np.zeros(0, dtype=np.int64),
        "stencil_weights": np.zeros(0, dtype=np.float64),
    }})
    write_arrays(out_dir, {{}}, parts=["rank-0"])
    send({{
        "elapsed_seconds": 0.0,
        "ok": True,
        "peak_rss_bytes": 1024,
        "result": {{"registration": resident["registration"], "state": resident["state"]}},
        "sequence": seq,
    }})
"""
    return _write_executable(tmp_path / "fake-tioga-worker", script)


def _fake_vorocrust_sampler(tmp_path: Path, *, mode: str = "ok") -> Path:
    script = f"""#!{sys.executable}
import pathlib, sys, time

mode = {json.dumps(mode)}
if mode == "sleep":
    time.sleep(10.0)
elif mode == "noisy":
    sys.stderr.write("x" * 65536)
    sys.stderr.flush()
    sys.exit(0)
elif mode == "huge_seeds":
    header = "x1coord, x2coord, x3coord, radius\\n"
    row = "0.25, 0.5, 0.5, 0.2, 1\\n"
    pathlib.Path("seeds.csv").write_text(header + row * 1000, encoding="utf-8")
else:
    pathlib.Path("seeds.csv").write_text(
        "x1coord, x2coord, x3coord, radius\\n"
        "0.25, 0.5, 0.5, 0.2, 1\\n"
        "0.75, 0.5, 0.5, 0.2, 1\\n"
        "-1.0, 0.5, 0.5, 0.2, 0\\n",
        encoding="utf-8",
    )
"""
    return _write_executable(tmp_path / f"fake-vc-mesh-{mode}", script)


def _fake_vorocrust_worker(tmp_path: Path, param_log: Path) -> Path:
    script = f"""#!{sys.executable}
import hashlib, json, os, sys
import numpy as np

PREFIX = "@phydrax-worker "
PARAM_LOG = {json.dumps(str(param_log))}
DIGEST = {json.dumps(_DIGEST)}
protocol = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def send(record):
    protocol.write(PREFIX + json.dumps(record, sort_keys=True, separators=(",", ":")) + "\\n")
    protocol.flush()


def write_arrays(directory, arrays):
    records = []
    for name, value in sorted(arrays.items()):
        arr = np.ascontiguousarray(value)
        with open(os.path.join(directory, f"{{name}}.npy"), "wb") as stream:
            np.lib.format.write_array(stream, arr, version=(1, 0))
        records.append({{
            "dtype": arr.dtype.str,
            "name": name,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "shape": list(arr.shape),
        }})
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump({{"arrays": records, "parts": []}}, stream, sort_keys=True, separators=(",", ":"))


send({{
    "hello": {{
        "identity": {{
            "provider": "vorocrust",
            "revision": "fake-vc-r1",
            "source_sha256": DIGEST,
            "config_sha256": DIGEST,
            "library_sha256": DIGEST,
            "openmp": False,
            "operations": ["extract"],
        }},
        "memory_enforcement": "peak-rss-audit",
        "ranks": 1,
    }},
    "ok": True,
}})

for line in sys.stdin:
    req = json.loads(line)
    seq = req["sequence"]
    if req["operation"] == "close":
        send({{"elapsed_seconds": 0.0, "ok": True, "peak_rss_bytes": 1, "result": {{}}, "sequence": seq}})
        break
    params = req["parameters"]
    with open(PARAM_LOG, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(params, sort_keys=True) + "\\n")
    required = ("maximum_vertices", "maximum_faces", "maximum_connectivity_entries")
    if any(type(params.get(k)) is not int or params[k] <= 0 for k in required):
        send({{"error": "missing limit key", "kind": "invalid_request", "ok": False, "peak_rss_bytes": 1, "sequence": seq}})
        continue
    grid = np.stack(np.meshgrid((0.0, 0.5, 1.0), (0.0, 1.0), (0.0, 1.0), indexing="ij"), axis=-1).reshape(-1, 3)
    faces = (
        ((0, 2, 3, 1), (2, 0)),
        ((0, 4, 5, 1), (0, 2)),
        ((3, 7, 6, 2), (2, 0)),
        ((0, 4, 6, 2), (0, 2)),
        ((1, 5, 7, 3), (0, 2)),
        ((4, 6, 7, 5), (0, 1)),
        ((8, 10, 11, 9), (1, 2)),
        ((4, 8, 9, 5), (2, 1)),
        ((6, 10, 11, 7), (1, 2)),
        ((6, 4, 8, 10), (2, 1)),
        ((5, 9, 11, 7), (1, 2)),
    )
    loops = [np.asarray(loop, dtype=np.int64) for loop, _ in faces]
    write_arrays(req["output"], {{
        "vertices": grid.astype(np.float64),
        "face_offsets": np.concatenate(([0], np.cumsum([loop.size for loop in loops]))).astype(np.int64),
        "face_vertices": np.concatenate(loops).astype(np.int64),
        "face_seeds": np.asarray([pair for _, pair in faces], dtype=np.int64),
        "seed_points": np.asarray(((0.25, 0.5, 0.5), (0.75, 0.5, 0.5), (-1.0, 0.5, 0.5)), dtype=np.float64),
        "seed_regions": np.asarray((1, 1, 0), dtype=np.int64),
    }})
    send({{"elapsed_seconds": 0.0, "ok": True, "peak_rss_bytes": 1024, "result": {{}}, "sequence": seq}})
"""
    return _write_executable(tmp_path / "fake-vorocrust-worker", script)


def _fake_mmg_worker(tmp_path: Path) -> Path:
    script = f"""#!{sys.executable}
import hashlib, json, os, sys
import numpy as np

PREFIX = "@phydrax-worker "
protocol = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def send(record):
    protocol.write(PREFIX + json.dumps(record, sort_keys=True, separators=(",", ":")) + "\\n")
    protocol.flush()


def write_arrays(directory, arrays):
    records = []
    for name, value in sorted(arrays.items()):
        arr = np.ascontiguousarray(value)
        with open(os.path.join(directory, f"{{name}}.npy"), "wb") as stream:
            np.lib.format.write_array(stream, arr, version=(1, 0))
        records.append({{
            "dtype": arr.dtype.str,
            "name": name,
            "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "shape": list(arr.shape),
        }})
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump({{"arrays": records, "parts": []}}, stream, sort_keys=True, separators=(",", ":"))


send({{
    "hello": {{
        "identity": {{
            "provider": "mmg",
            "collective": False,
            "release": "5.8.0-fake",
            "git_commit": "0" * 40,
            "backends": ["mmg2d", "mmg3d", "mmgs"],
            "lagrangian": {{"mmg2d": False, "mmg3d": False, "mmgs": False}},
            "parmmg": False,
        }},
        "memory_enforcement": "peak-rss-audit",
        "ranks": 1,
    }},
    "ok": True,
}})

for line in sys.stdin:
    req = json.loads(line)
    seq = req["sequence"]
    if req["operation"] == "close":
        send({{"elapsed_seconds": 0.0, "ok": True, "peak_rss_bytes": 1, "result": {{}}, "sequence": seq}})
        break
    in_dir = req["input"]
    out_dir = req["output"]
    vertices = np.load(os.path.join(in_dir, "vertices.npy"))
    cells = np.load(os.path.join(in_dir, "cells.npy"))
    cell_refs = np.load(os.path.join(in_dir, "cell_references.npy"))
    facets = np.load(os.path.join(in_dir, "edges.npy"))
    facet_refs = np.load(os.path.join(in_dir, "edge_references.npy"))
    required_v = np.load(os.path.join(in_dir, "vertex_required.npy"))
    out = {{
        "vertices": vertices.astype(np.float64),
        "cells": cells.astype(np.int64),
        "cell_references": cell_refs.astype(np.int64),
        "facets": facets.astype(np.int64),
        "facet_references": facet_refs.astype(np.int64),
        "required_vertex_targets": np.flatnonzero(required_v).astype(np.int64),
    }}
    metric_path = os.path.join(in_dir, "metric.npy")
    if os.path.exists(metric_path):
        out["metric"] = np.load(metric_path).astype(np.float64)
    write_arrays(out_dir, out)
    send({{
        "elapsed_seconds": 0.0,
        "ok": True,
        "peak_rss_bytes": 1024,
        "result": {{"interpolation": None, "adapted_metric": False}},
        "sequence": seq,
    }})
"""
    return _write_executable(tmp_path / "fake-mmg-worker", script)


# ---------------------------------------------------------------------------
# Worker request limit schemas and binary exchange round-trip contracts
# ---------------------------------------------------------------------------


def test_worker_request_limit_schemas_and_exchange_roundtrip(tmp_path: Path) -> None:
    default_policy = NativeWorkerPolicy()
    tight_policy = NativeWorkerPolicy(
        maximum_input_exchange_bytes=16_384,
        maximum_output_exchange_bytes=16_384,
    )

    omega_limits = _omega_h.OmegaHProvider._entity_limits(default_policy, 3, 100, 200)
    omega_tight = _omega_h.OmegaHProvider._entity_limits(tight_policy, 3, 100, 200)
    assert set(omega_limits) == {
        "maximum_vertices",
        "maximum_cells",
        "maximum_connectivity_entries",
    }
    assert all(isinstance(v, int) and v > 0 for v in omega_limits.values())
    assert omega_tight["maximum_vertices"] <= omega_limits["maximum_vertices"]
    assert omega_tight["maximum_cells"] <= omega_limits["maximum_cells"]
    assert omega_tight["maximum_connectivity_entries"] == 4 * omega_tight["maximum_cells"]

    tioga_limits = _tioga._registration_limits(default_policy)
    tioga_tight = _tioga._registration_limits(tight_policy)
    assert set(tioga_limits) == {
        "maximum_vertices",
        "maximum_cells",
        "maximum_connectivity_entries",
    }
    assert all(isinstance(v, int) and v > 0 for v in tioga_limits.values())
    assert tioga_tight["maximum_vertices"] < tioga_limits["maximum_vertices"]
    assert tioga_tight["maximum_cells"] < tioga_limits["maximum_cells"]
    assert (
        tioga_tight["maximum_connectivity_entries"]
        < tioga_limits["maximum_connectivity_entries"]
    )

    vc_limits = _vorocrust._extraction_limits(default_policy)
    vc_tight = _vorocrust._extraction_limits(tight_policy)
    assert set(vc_limits) == {
        "maximum_vertices",
        "maximum_faces",
        "maximum_connectivity_entries",
    }
    assert all(isinstance(v, int) and v > 0 for v in vc_limits.values())
    assert vc_tight["maximum_vertices"] < vc_limits["maximum_vertices"]
    assert vc_tight["maximum_faces"] < vc_limits["maximum_faces"]
    assert (
        vc_tight["maximum_connectivity_entries"]
        < vc_limits["maximum_connectivity_entries"]
    )

    # Verify binary exchange round-trip preserves schema dtypes, shapes, and checksums.
    exchange_dir = tmp_path / "exchange_schema_roundtrip"
    exchange_dir.mkdir()
    sample = {
        "cells": np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        "coordinates": np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        "vertex_global_ids": np.asarray([10, 20, 30, 40], dtype=np.int64),
    }
    manifest = write_exchange(exchange_dir, sample, maximum_bytes=1_000_000)
    loaded = read_exchange(exchange_dir, maximum_bytes=1_000_000)
    assert loaded.manifest.manifest_sha256 == manifest.manifest_sha256
    for name, expected in sample.items():
        actual = loaded.arrays[name]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert not actual.flags.writeable
        np.testing.assert_array_equal(actual, expected)

    # Tampering with an exchange payload must fail checksum verification.
    # Copy to a fresh directory so tampering does not overwrite an open read-only
    # np.memmap handle (which Windows refuses with EINVAL).
    tampered_dir = tmp_path / "exchange_schema_tampered"
    shutil.copytree(exchange_dir, tampered_dir)
    coords_path = tampered_dir / "coordinates.npy"
    raw = bytearray(coords_path.read_bytes())
    raw[-1] ^= 0xFF
    coords_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_exchange(tampered_dir, maximum_bytes=1_000_000)


@posix_worker
def test_omega_h_tioga_vorocrust_send_required_limit_keys(tmp_path: Path) -> None:
    # Omega_h
    oh_log = tmp_path / "omega_h_params.jsonl"
    oh_worker = _fake_omega_h_worker(tmp_path, oh_log)
    mesh = _unit_square_mesh()
    source = certify_cell_mesh(mesh, _SI)
    with OmegaHProvider(oh_worker) as provider:
        oh_result = provider.execute(source, _uniform_2d_metric(mesh))
    assert oh_result.target is not None
    assert oh_result.target.audit.passed
    oh_params = json.loads(oh_log.read_text(encoding="utf-8").splitlines()[0])
    for key in ("maximum_vertices", "maximum_cells", "maximum_connectivity_entries"):
        assert isinstance(oh_params[key], int) and oh_params[key] > 0

    # TIOGA
    tg_log = tmp_path / "tioga_params.jsonl"
    tg_worker = _fake_tioga_worker(tmp_path, tg_log)
    assembly = MeshAssembly((_hex_part("bg"), _hex_part("body", origin=(0.2, 0.0, 0.0))))
    with TiogaProvider(TiogaOptions(executable=str(tg_worker))) as tg_provider:
        tg_result = tg_provider.execute(assembly)
        moved_coords = np.asarray(
            _part_mesh(assembly.part("body")).coordinates, dtype=np.float64
        ) + np.asarray((0.1, 0.0, 0.0), dtype=np.float64)
        tg_moved = tg_provider.move(tg_result, {"body": moved_coords})
    assert tg_moved.registration.session_id == tg_result.registration.session_id
    tg_records = [
        json.loads(line) for line in tg_log.read_text(encoding="utf-8").splitlines()
    ]
    assert len(tg_records) == 2
    reg_params = tg_records[0]["parameters"]
    for key in ("maximum_vertices", "maximum_cells", "maximum_connectivity_entries"):
        assert isinstance(reg_params[key], int) and reg_params[key] > 0
    assert reg_params["session_id"] == tg_result.registration.session_id
    assert tg_records[1]["parameters"]["session_id"] == tg_result.registration.session_id

    # VoroCrust
    vc_log = tmp_path / "vorocrust_params.jsonl"
    vc_sampler = _fake_vorocrust_sampler(tmp_path, mode="ok")
    vc_worker = _fake_vorocrust_worker(tmp_path, vc_log)
    with VoroCrustProvider(vc_sampler, vc_worker) as vc_provider:
        vc_result = vc_provider.execute(_unit_cube_surface(), VoroCrustOptions(1.0))
    assert vc_result.audit.passed
    vc_params = json.loads(vc_log.read_text(encoding="utf-8").splitlines()[0])
    for key in ("maximum_vertices", "maximum_faces", "maximum_connectivity_entries"):
        assert isinstance(vc_params[key], int) and vc_params[key] > 0


# ---------------------------------------------------------------------------
# Omega_h multi-block tetrahedral facets & curved geometry refusal
# ---------------------------------------------------------------------------


def test_omega_h_multiblock_tetrahedral_polyhedral_facets() -> None:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    block_a = CellBlock(
        "region-a",
        "tetrahedron",
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
        global_ids=np.asarray((100,), dtype=np.int64),
    )
    block_b = CellBlock(
        "region-b",
        "tetrahedron",
        np.asarray(((4, 1, 3, 2),), dtype=np.int32),
        global_ids=np.asarray((200,), dtype=np.int64),
    )
    mesh = CellMesh(
        points,
        (block_a, block_b),
        vertex_global_ids=np.asarray((1, 2, 3, 4, 5), dtype=np.int64),
    )
    assert isinstance(mesh.connectivity, PolyhedralConnectivity)
    facets = _omega_h._facet_rows(mesh)
    assert facets.ndim == 2 and facets.shape[1] == 3 and facets.shape[0] > 0

    facet_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    patch = MeshPatch("exterior", _mesh_scope(mesh, 2, facet_ids[:2]))
    source = certify_cell_mesh(mesh, _SI, patches=(patch,))
    vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    metric = MeshMetricField(
        _mesh_scope(mesh, 0, np.sort(vids)),
        np.tile(np.eye(3, dtype=np.float64), (vids.size, 1, 1)),
        minimum_size=1.0,
        maximum_size=1.0,
        maximum_anisotropy=1.0,
    )
    carrier = _omega_h._carrier(source, metric, (), OmegaHOptions())
    assert facets.shape == (7, 3)
    assert carrier.arrays["facet_vertices"].shape == (2, 3)
    assert carrier.classification.facet_patches


def test_omega_h_refuses_curved_high_order_geometry() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    triangles = np.asarray(((0, 1, 2),), dtype=np.int32)
    mesh = CellMesh.from_triangles(points, triangles)
    p2 = lagrange_element("triangle", 2)
    # Curve the hypotenuse midpoint outward slightly to create valid order-2 geometry.
    curved_nodes = np.asarray(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.5, 0.0),
            (0.55, 0.55),
            (0.0, 0.5),
        ),
        dtype=np.float64,
    )
    geometry = CellGeometrySpec(
        {mesh.blocks[0].name: p2},
        {mesh.blocks[0].name: np.asarray(((0, 1, 2, 3, 4, 5),), dtype=np.int32)},
        curved_nodes,
    )
    source = certify_cell_mesh(mesh, _SI, geometry=geometry)
    provider = OmegaHProvider("/nonexistent-omega-h-worker")
    with pytest.raises(MeshingFailure, match="curved") as caught:
        provider.execute(source, _uniform_2d_metric(mesh))
    assert caught.value.category is MeshingFailureCategory.UNSUPPORTED_CAPABILITY
    assert provider.worker(1).launches == 0


# ---------------------------------------------------------------------------
# Periodic quotient refusal (MMG & Omega_h) & MMG boundary scopes
# ---------------------------------------------------------------------------


def test_mmg_and_omega_h_refuse_periodic_quotient_meshes() -> None:
    periodic = _periodic_tetra_source()
    mmg_provider = MmgProvider(executable="/nonexistent-mmg-worker")
    with pytest.raises(MeshingFailure, match="periodic") as mmg_err:
        mmg_provider.plan(periodic)
    assert mmg_err.value.category is MeshingFailureCategory.UNSUPPORTED_CAPABILITY
    assert mmg_provider.worker.launches == 0

    mesh = periodic.mesh
    vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    metric = MeshMetricField(
        _mesh_scope(mesh, 0, np.sort(vids)),
        np.tile(np.eye(3, dtype=np.float64) * 4.0, (vids.size, 1, 1)),
        minimum_size=0.5,
        maximum_size=0.5,
        maximum_anisotropy=1.0,
    )
    oh_provider = OmegaHProvider("/nonexistent-omega-h-worker")
    with pytest.raises(MeshingFailure, match="periodic") as oh_err:
        oh_provider.execute(periodic, metric)
    assert oh_err.value.category is MeshingFailureCategory.UNSUPPORTED_CAPABILITY
    assert oh_provider.worker(1).launches == 0


def test_mmg_resolves_boundary_owned_scopes_by_boundary_vertex_identity() -> None:
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    tets = np.asarray(((0, 1, 2, 3),), dtype=np.int32)
    vertex_ids = np.asarray((101, 202, 303, 404), dtype=np.int64)
    volume_mesh = CellMesh.from_tetrahedra(
        points,
        tets,
        vertex_global_ids=vertex_ids,
        cell_global_ids=np.asarray((500,), dtype=np.int64),
    )
    # Build a boundary SurfaceModel with permuted triangle ordering and disjoint IDs.
    boundary_triangles = np.asarray(
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32
    )
    boundary_cell_ids = np.asarray((9001, 9002, 9003, 9004), dtype=np.int64)
    boundary = SurfaceModel.from_triangles(
        points,
        boundary_triangles,
        SurfaceMetadata(
            source_id="tet-boundary",
            source_revision="b0",
            coordinate_contract=_SI,
            provenance=("mmg-boundary-contract",),
        ),
        vertex_global_ids=vertex_ids,
        cell_global_ids=boundary_cell_ids,
    )
    # Confirm boundary cell IDs are strictly disjoint from volume face entity IDs.
    volume_face_ids = np.asarray(volume_mesh.entity_set(2).entity_ids, dtype=np.int64)
    assert np.intersect1d(volume_face_ids, boundary_cell_ids).size == 0

    bmesh = boundary.mesh
    patch_scope = _mesh_scope(bmesh, 2, np.asarray((9001,), dtype=np.int64))
    zone_scope = _mesh_scope(bmesh, 2, np.asarray((9004,), dtype=np.int64))
    patch = MeshPatch("bottom-wall", patch_scope)
    fzone = MeshZone("slanted-face", MeshZoneRole.BOUNDARY, zone_scope)

    source = certify_cell_mesh(
        volume_mesh,
        _SI,
        boundary=boundary,
        patches=(patch,),
        zones=(fzone,),
    )
    facet_refs, boundaries = _mmg._boundaries(source, None)
    assert len(boundaries) == 2
    assert int(np.count_nonzero(facet_refs != 0)) == 2

    # Check exact geometric match on the volume carrier's faces.
    carrier_face_verts = vertex_ids[_mmg._entity_vertices(volume_mesh, 2)]
    bottom_ref = next(
        b.reference for b in boundaries if any(p.name == "bottom-wall" for p in b.patches)
    )
    slanted_ref = next(
        b.reference
        for b in boundaries
        if b.zone is not None and b.zone.name == "slanted-face"
    )
    bottom_row = int(np.flatnonzero(facet_refs == bottom_ref)[0])
    slanted_row = int(np.flatnonzero(facet_refs == slanted_ref)[0])
    assert set(carrier_face_verts[bottom_row].tolist()) == {101, 202, 303}
    assert set(carrier_face_verts[slanted_row].tolist()) == {202, 303, 404}

    # Foreign scope from an unrelated mesh must fail with INVALID_SOURCE.
    unrelated = _unit_tet_surface().mesh
    foreign_scope = _mesh_scope(
        unrelated, 2, np.asarray(unrelated.entity_set(2).entity_ids[:1], dtype=np.int64)
    )
    with pytest.raises(MeshingFailure) as foreign_err:
        _mmg._facet_scope_mask(
            source,
            foreign_scope,
            "Patch 'foreign'",
            facet_ids=volume_face_ids,
            carrier_global_verts=None,
        )
    assert foreign_err.value.category is MeshingFailureCategory.INVALID_SOURCE


# ---------------------------------------------------------------------------
# Gmsh contracts, preflight, locks, options, and declared losses
# ---------------------------------------------------------------------------


def _attach_box_tessellation(box: BRepModel) -> BRepModel:
    """Attach an exact pure-Python planar tessellation + fidelity certificate."""
    domain = MeshingDomain.from_brep(box)
    pts = np.asarray(box.geometry.vertex_points, dtype=np.float64)
    quads = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    )
    tris = np.asarray(
        [tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))],
        dtype=np.int32,
    )
    face_ids = np.repeat(np.arange(6, dtype=np.int32), 2)
    params = np.zeros((12, 3, 2), dtype=np.float64)
    for idx, (tri, face) in enumerate(zip(tris, face_ids, strict=True)):
        patch = box.patches[int(face)]
        p0 = np.asarray(patch.evaluate(jnp.asarray(((0.0, 0.0),))), dtype=np.float64)[0]
        pu = (
            np.asarray(patch.evaluate(jnp.asarray(((1.0, 0.0),))), dtype=np.float64)[0]
            - p0
        )
        pv = (
            np.asarray(patch.evaluate(jnp.asarray(((0.0, 1.0),))), dtype=np.float64)[0]
            - p0
        )
        basis = np.column_stack((pu, pv))
        for corner, vid in enumerate(tri):
            uv, *_ = np.linalg.lstsq(basis, pts[int(vid)] - p0, rcond=None)
            params[idx, corner] = uv
    mesh = CellMesh.from_triangles(
        pts,
        tris,
        vertex_global_ids=np.arange(8, dtype=np.int64),
        cell_global_ids=np.arange(12, dtype=np.int64),
        numeric_version=box.source_revision,
    )
    coord_geom = CellGeometrySpec.affine(mesh)
    root_geom_id = cell_geometry_id(coord_geom)
    root_topo_id = mesh.topology_id
    face_keys = domain.scope_entity_key_banks[2]
    entity_ids = tuple(face_keys[int(f)][0] for f in face_ids)
    occ_paths = tuple(face_keys[int(f)][1] for f in face_ids)
    witness = SurfaceChartWitness(
        geometry_id=root_geom_id,
        topology_id=root_topo_id,
        domain_id=domain.domain_id,
        cell_global_ids=np.arange(12, dtype=np.int64),
        patches=face_ids,
        charts=params,
        source_root_cell_ids=np.arange(12, dtype=np.int64),
        source_piece_ids=tuple((int(f),) for f in face_ids),
        geometry_entity_ids=entity_ids,
        occurrence_paths=occ_paths,
        root_mesh_cell_bindings=tuple(
            SurfaceRootMeshCellBinding(root_geom_id, root_topo_id, i) for i in range(12)
        ),
    )
    policy = BRepTessellationPolicy()
    tess = BRepTessellation(
        linear_deflection=policy.linear_deflection,
        angular_deflection=policy.angular_deflection,
        source_revision=box.source_revision,
        policy_id=policy.policy_id,
        vertices=pts,
        triangles=tris,
        face_ids=face_ids,
        parameters=params,
        deviation_bounds=np.zeros(12, dtype=np.float64),
        normal_bounds=np.zeros(12, dtype=np.float64),
        vertex_source_dimensions=np.zeros(8, dtype=np.int8),
        vertex_source_indices=np.arange(8, dtype=np.int32),
        vertex_parameters=np.zeros((8, 2), dtype=np.float64),
        triangle_occurrence_ids=np.zeros(12, dtype=np.int32),
        vertex_occurrence_ids=np.zeros(8, dtype=np.int32),
        vertex_global_ids=np.arange(8, dtype=np.int64),
        triangle_global_ids=np.arange(12, dtype=np.int64),
        source_chart_witness=witness,
    )
    boundary = MeshingDomainBoundarySource(domain, tuple(range(len(domain.patches))))
    binding = MeshCertificateBinding(mesh, coord_geom, "affine", source=boundary)
    certificate = SourceFidelityCertificate._from_computed(
        binding,
        boundary,
        policy.linear_deflection,
        policy.angular_deflection,
        np.zeros((12, 2), dtype=np.float64),
        0.0,
        0.0,
        0.0,
        0.0,
        np.zeros(12, dtype=np.float64),
        0.0,
        tuple(range(12)),
        tuple(int(f) for f in face_ids),
        occ_paths,
        witness,
        None,
        (),
    )
    return BRepModel(
        geometry=box.geometry,
        patches=box.patches,
        parameter_bounds=box.parameter_bounds,
        orientation=box.orientation,
        trim_domains=box.trim_domains,
        physical_tags=box.physical_tags,
        coordinate_contract=box.coordinate_contract,
        report=box.report,
        tessellation=tess,
        tessellation_certificate=certificate,
    )


def _tessellated_box() -> BRepModel:
    return _attach_box_tessellation(
        brep_box(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            coordinate_contract=_SI,
            tessellation=None,
        )
    )


def _reconstruction() -> SurfaceReconstructionControl:
    return SurfaceReconstructionControl(0.5, 0.05)


def _surface_spec(
    source: BRepModel | SurfaceModel,
    *,
    maximum_deviation: float | None = None,
    maximum_normal_deviation: float | None = None,
    quality_target: MeshQualityTarget | None = None,
    background_metric: BackgroundMetricControl | None = None,
) -> SurfaceMeshingSpec:
    scope = MeshingScope.whole(source, 2)
    return SurfaceMeshingSpec(
        CellMeshingTarget(2, 3, CellFamilyPolicy(required=("triangle",))),
        scope,
        size_controls=(
            UniformSizeControl(scope, 0.5, strength=SizeControlStrength.SOFT),
        ),
        maximum_deviation=maximum_deviation,
        maximum_normal_deviation=maximum_normal_deviation,
        quality_target=quality_target,
        background_metric=background_metric,
    )


def test_gmsh_preflight_and_audit_enforce_quality_and_deviation() -> None:
    provider = GmshProvider()
    box = _tessellated_box()
    # BRep preflight refuses maximum_deviation (surface & volume) and maximum_normal_deviation.
    dev_report = provider.validate(box, _surface_spec(box, maximum_deviation=1e-2))
    assert not dev_report.supported
    assert any("maximum_deviation" in item for item in dev_report.unsupported)

    norm_report = provider.validate(box, _surface_spec(box, maximum_normal_deviation=0.1))
    assert not norm_report.supported
    assert any("maximum_normal_deviation" in item for item in norm_report.unsupported)

    vol_scope = MeshingScope.whole(box, 3)
    vol_spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        vol_scope,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(vol_scope, 0.5, strength=SizeControlStrength.SOFT),
        ),
        maximum_deviation=1e-2,
    )
    vol_report = provider.validate(box, vol_spec)
    assert not vol_report.supported
    assert any("maximum_deviation" in item for item in vol_report.unsupported)

    # Remesh preflight refuses maximum_deviation == 0.0 and discloses weakened guarantees > 0.
    surface = _unit_tet_surface()
    reconstruction = _reconstruction()
    zero_remesh = SurfaceRemeshingSpec(
        _surface_spec(surface, maximum_deviation=0.0), surface.mesh.mesh_id
    )
    zero_report = provider.validate(surface, zero_remesh, reconstruction=reconstruction)
    assert not zero_report.supported
    assert any("zero maximum_deviation" in item for item in zero_report.unsupported)

    pos_remesh = SurfaceRemeshingSpec(
        _surface_spec(surface, maximum_deviation=0.05, maximum_normal_deviation=0.2),
        surface.mesh.mesh_id,
    )
    pos_report = provider.validate(surface, pos_remesh, reconstruction=reconstruction)
    assert pos_report.supported
    assert any("maximum_deviation" in item for item in pos_report.weakened_guarantees)
    assert any(
        "maximum_normal_deviation" in item for item in pos_report.weakened_guarantees
    )

    # Direct audit gate on _audit_gmsh_mesh:
    # Acute triangle in 3D with corner angle < 30 degrees (pi/6).
    acute_mesh = CellMesh.from_triangles(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.1, 0.0)), dtype=np.float64),
        np.asarray(((0, 1, 2),), dtype=np.int32),
    )
    ref_surface = SurfaceModel.from_triangles(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.1, 0.0)), dtype=np.float64),
        np.asarray(((0, 1, 2),), dtype=np.int32),
        SurfaceMetadata(
            source_id="flat-tri",
            source_revision="0",
            coordinate_contract=_SI,
            provenance=("gmsh-quality-contract",),
        ),
    )
    org = _gmsh_execute._Organization(
        acute_mesh, None, (), (), (), (), 0, None, _gmsh_execute._EvidenceSection()
    )
    # Hard quality_target must fail compliance (which execute raises as COMPLIANCE_FAILED).
    hard_spec = _surface_spec(
        ref_surface, quality_target=MeshQualityTarget(minimum_angle=0.5, hard=True)
    )
    _, hard_compliance = _gmsh_execute._audit_gmsh_mesh(
        hard_spec,
        ref_surface,
        hard_spec.specification_id,
        CellGeometrySpec.affine(acute_mesh),
        org,
        {"triangle"},
        0.0,
        False,
        False,
        0,
        (),
    )
    assert not hard_compliance.passed
    assert any(
        issue.startswith("quality_target:minimum_angle:")
        for issue in hard_compliance.issues
    )

    # Soft quality_target passes compliance and reports achieved minimum_angle.
    soft_spec = _surface_spec(
        ref_surface, quality_target=MeshQualityTarget(minimum_angle=0.5, hard=False)
    )
    _, soft_compliance = _gmsh_execute._audit_gmsh_mesh(
        soft_spec,
        ref_surface,
        soft_spec.specification_id,
        CellGeometrySpec.affine(acute_mesh),
        org,
        {"triangle"},
        0.0,
        False,
        False,
        0,
        (),
    )
    assert soft_compliance.passed
    assert "minimum_angle" in dict(soft_compliance.achieved)

    # Stricter maximum_deviation fails when two-sided remesh section exceeds bound.
    dev_spec = _surface_spec(ref_surface, maximum_deviation=0.01)
    remesh_section = _gmsh_execute._EvidenceSection(
        achieved=(
            ("surface_maximum_remesh_to_source_distance", 0.05),
            ("surface_maximum_source_to_remesh_distance", 0.02),
        )
    )
    _, dev_compliance = _gmsh_execute._audit_gmsh_mesh(
        dev_spec,
        ref_surface,
        dev_spec.specification_id,
        CellGeometrySpec.affine(acute_mesh),
        org,
        {"triangle"},
        0.0,
        False,
        False,
        0,
        (remesh_section,),
    )
    assert not dev_compliance.passed
    assert "maximum_deviation" in dev_compliance.issues

    # Tilted triangle fails maximum_normal_deviation; aligned triangle passes.
    tilted_mesh = CellMesh.from_triangles(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.1, 0.1)), dtype=np.float64),
        np.asarray(((0, 1, 2),), dtype=np.int32),
    )
    tilted_org = _gmsh_execute._Organization(
        tilted_mesh, None, (), (), (), (), 0, None, _gmsh_execute._EvidenceSection()
    )
    norm_spec = _surface_spec(ref_surface, maximum_normal_deviation=0.1)
    _, norm_compliance = _gmsh_execute._audit_gmsh_mesh(
        norm_spec,
        ref_surface,
        norm_spec.specification_id,
        CellGeometrySpec.affine(tilted_mesh),
        tilted_org,
        {"triangle"},
        0.0,
        False,
        False,
        0,
        (),
    )
    assert not norm_compliance.passed
    assert "maximum_normal_deviation" in norm_compliance.issues

    _, aligned_compliance = _gmsh_execute._audit_gmsh_mesh(
        norm_spec,
        ref_surface,
        norm_spec.specification_id,
        CellGeometrySpec.affine(acute_mesh),
        org,
        {"triangle"},
        0.0,
        False,
        False,
        0,
        (),
    )
    assert aligned_compliance.passed
    assert dict(aligned_compliance.achieved)["achieved_maximum_normal_deviation"] < 1e-12


def test_gmsh_resolves_spec_background_metric_and_rejects_conflicts() -> None:
    surface = _unit_tet_surface()
    bg_mesh = CellMesh.from_tetrahedra(
        np.asarray(
            ((-1.0, -1.0, -1.0), (3.0, -1.0, -1.0), (-1.0, 3.0, -1.0), (-1.0, -1.0, 3.0)),
            dtype=np.float64,
        ),
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
    )
    vids = np.sort(np.asarray(bg_mesh.vertex_global_ids, dtype=np.int64))
    scope = _mesh_scope(bg_mesh, 0, vids)
    bg_a = BackgroundMetricControl(
        bg_mesh,
        MeshMetricField(
            scope,
            np.tile(np.eye(3, dtype=np.float64) * 4.0, (4, 1, 1)),
            minimum_size=0.5,
            maximum_size=0.5,
            maximum_anisotropy=1.0,
        ),
        _SI,
    )
    bg_b = BackgroundMetricControl(
        bg_mesh,
        MeshMetricField(
            scope,
            np.tile(np.eye(3, dtype=np.float64) * 16.0, (4, 1, 1)),
            minimum_size=0.25,
            maximum_size=0.25,
            maximum_anisotropy=1.0,
        ),
        _SI,
    )
    default_provider = GmshProvider()
    bamg_provider = GmshProvider(GmshOptions(algorithm_2d=GmshSurfaceAlgorithm.BAMG))

    # BRep SurfaceMeshingSpec with embedded anisotropic background_metric is inspected
    # by preflight (rejected without BAMG, accepted and bound on plan with BAMG).
    box = _tessellated_box()
    brep_spec = _surface_spec(box, background_metric=bg_a)
    default_report = default_provider.validate(box, brep_spec)
    assert not default_report.supported
    assert any("BAMG" in item for item in default_report.unsupported)

    brep_plan = bamg_provider.plan(box, brep_spec)
    assert isinstance(brep_plan, GmshMeshingPlan)
    assert brep_plan.background_metric is not None
    assert brep_plan.background_metric.control_id == bg_a.control_id

    # Conflicting explicit vs spec background_metric raises ValueError
    with pytest.raises(ValueError, match="Conflicting background_metric"):
        bamg_provider.validate(box, brep_spec, background_metric=bg_b)
    with pytest.raises(ValueError, match="Conflicting background_metric"):
        bamg_provider.plan(box, brep_spec, background_metric=bg_b)

    # Remesh spec with embedded background_metric: anisotropic rejected, isotropic bound.
    aniso_remesh_spec = SurfaceRemeshingSpec(
        _surface_spec(surface, background_metric=bg_a), surface.mesh.mesh_id
    )
    aniso_report = bamg_provider.validate(
        surface, aniso_remesh_spec, reconstruction=_reconstruction()
    )
    assert not aniso_report.supported
    assert any("isotropic" in item for item in aniso_report.unsupported)

    bg_iso = BackgroundMetricControl(
        bg_mesh,
        MeshMetricField(
            scope,
            np.tile(np.eye(3, dtype=np.float64) * 4.0, (4, 1, 1)),
            minimum_size=0.5,
            maximum_size=0.5,
            maximum_anisotropy=1.0,
        ),
        _SI,
        mode=BackgroundMetricMode.ISOTROPIC,
    )
    remesh_spec = SurfaceRemeshingSpec(
        _surface_spec(surface, background_metric=bg_iso), surface.mesh.mesh_id
    )
    remesh_plan = default_provider.plan(
        surface, remesh_spec, reconstruction=_reconstruction()
    )
    assert isinstance(remesh_plan, GmshRemeshingPlan)
    assert remesh_plan.background_metric is not None
    assert remesh_plan.background_metric.control_id == bg_iso.control_id


def test_gmsh_preserves_occurrence_paths_in_geometry_association() -> None:
    box = _tessellated_box()
    keys, paths = _gmsh_import._source_entity_bindings(
        box, 2, np.asarray((0, 1, 2), dtype=np.int32)
    )
    assert len(keys) == 3
    assert paths == (("solid-0",), ("solid-0",), ("solid-0",))

    # Build a single-occurrence nested assembly BRep model with custom path.
    nested_assembly = BRepAssemblyGraph(
        roots=(BRepAssemblyUse("top-assy", definition_id="sub-def"),),
        definitions=(
            BRepAssemblyDefinition(
                "sub-def", (BRepAssemblyUse("inner-part", solid_index=0),)
            ),
        ),
        solid_count=1,
    )
    orig = box.geometry
    nested_geometry = BRepGeometry(
        vertex_points=orig.vertex_points,
        vertex_exact_points=orig.vertex_exact_points,
        vertex_roots=orig.vertex_roots,
        curves=orig.curves,
        edge_curves=orig.edge_curves,
        edge_ranges=orig.edge_ranges,
        edge_vertices=orig.edge_vertices,
        edge_endpoint_roots=orig.edge_endpoint_roots,
        pcurves=orig.pcurves,
        coedge_edges=orig.coedge_edges,
        coedge_senses=orig.coedge_senses,
        coedge_endpoint_roots=orig.coedge_endpoint_roots,
        face_loops=orig.face_loops,
        shell_faces=orig.shell_faces,
        shell_orientations=orig.shell_orientations,
        solid_shells=orig.solid_shells,
        assembly_graph=nested_assembly,
    )
    nested_box = _attach_box_tessellation(
        BRepModel(
            geometry=nested_geometry,
            patches=box.patches,
            parameter_bounds=box.parameter_bounds,
            orientation=box.orientation,
            trim_domains=box.trim_domains,
            physical_tags=box.physical_tags,
            coordinate_contract=box.coordinate_contract,
            report=box.report,
        )
    )
    assert nested_box.tessellation is not None
    boundary_mesh = CellMesh.from_triangles(
        np.asarray(nested_box.tessellation.vertices, dtype=np.float64),
        np.asarray(nested_box.tessellation.triangles, dtype=np.int32),
    )
    association, _, _ = _gmsh_evidence._boundary_association(
        nested_box, boundary_mesh, 8.0
    )
    assert association.source_occurrence_paths is not None
    assert all(
        path == ("top-assy", "inner-part") for path in association.source_occurrence_paths
    )


def test_gmsh_plans_bind_support_reports() -> None:
    provider = GmshProvider()
    box = _tessellated_box()
    spec_a = _surface_spec(box)
    spec_b = SurfaceMeshingSpec(
        CellMeshingTarget(2, 3, CellFamilyPolicy(required=("triangle",))),
        MeshingScope.whole(box, 2),
        size_controls=(
            UniformSizeControl(
                MeshingScope.whole(box, 2), 0.25, strength=SizeControlStrength.SOFT
            ),
        ),
    )
    support_a = provider.validate(box, spec_a)
    support_b = provider.validate(box, spec_b)
    assert support_a.supported and support_b.supported

    # Matching report succeeds; mismatched report fails ValueError and incompatible
    # options fail UNSUPPORTED_COMBINATION during constructor re-validation.
    GmshMeshingPlan(box, spec_a, GmshOptions(), support_a)
    with pytest.raises(ValueError, match="support report is not bound"):
        GmshMeshingPlan(box, spec_a, GmshOptions(), support_b)
    with pytest.raises(MeshingFailure, match="Netgen") as netgen_err:
        GmshMeshingPlan(box, spec_a, GmshOptions(optimize_netgen=True), support_a)
    assert netgen_err.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION

    # Same binding check for GmshRemeshingPlan.
    surface = _unit_tet_surface()
    reconstruction = _reconstruction()
    remesh_a = SurfaceRemeshingSpec(_surface_spec(surface), surface.mesh.mesh_id)
    remesh_b = SurfaceRemeshingSpec(
        _surface_spec(surface, maximum_deviation=0.1), surface.mesh.mesh_id
    )
    r_support_a = provider.validate(surface, remesh_a, reconstruction=reconstruction)
    r_support_b = provider.validate(surface, remesh_b, reconstruction=reconstruction)
    GmshRemeshingPlan(surface, remesh_a, GmshOptions(), r_support_a, reconstruction)
    with pytest.raises(ValueError, match="support report is not bound"):
        GmshRemeshingPlan(surface, remesh_a, GmshOptions(), r_support_b, reconstruction)


def test_gmsh_preflight_refuses_source_only_brep_without_tessellation() -> None:
    source_only = brep_box(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI, tessellation=None
    )
    assert source_only.tessellation is None
    assert _gmsh_import._source_scale(source_only) == pytest.approx(1.0)

    provider = GmshProvider()
    spec = _surface_spec(source_only)
    report = provider.validate(source_only, spec)
    assert not report.supported
    assert any("tessellated BRepModel" in item for item in report.unsupported)

    # Also verify with a background_metric so preflight does not crash on require_tessellation().
    bg_mesh = CellMesh.from_tetrahedra(
        np.asarray(
            ((-1.0, -1.0, -1.0), (3.0, -1.0, -1.0), (-1.0, 3.0, -1.0), (-1.0, -1.0, 3.0)),
            dtype=np.float64,
        ),
        np.asarray(((0, 1, 2, 3),), dtype=np.int32),
    )
    vids = np.sort(np.asarray(bg_mesh.vertex_global_ids, dtype=np.int64))
    bg = BackgroundMetricControl(
        bg_mesh,
        MeshMetricField(
            _mesh_scope(bg_mesh, 0, vids),
            np.tile(np.eye(3, dtype=np.float64) * 4.0, (4, 1, 1)),
            minimum_size=0.5,
            maximum_size=0.5,
            maximum_anisotropy=1.0,
        ),
        _SI,
    )
    report_bg = provider.validate(source_only, spec, background_metric=bg)
    assert not report_bg.supported
    assert any("tessellated BRepModel" in item for item in report_bg.unsupported)

    with pytest.raises(MeshingFailure) as caught:
        provider.plan(source_only, spec)
    assert caught.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION


class _StubGmshModule(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("gmsh")
        self.__version__ = "4.13.0-stub"
        self._initialized = False
        self.initialize_calls = 0
        self.finalize_calls = 0
        self.options_history: list[tuple[str, float]] = []
        self.options_state: dict[str, float] = {}
        self.option = types.SimpleNamespace(setNumber=self._set_number)

    def _set_number(self, name: str, value: float) -> None:
        self.options_history.append((name, float(value)))
        self.options_state[name] = float(value)

    def isInitialized(self) -> int:
        return 1 if self._initialized else 0

    def initialize(self) -> None:
        self.initialize_calls += 1
        self._initialized = True

    def finalize(self) -> None:
        self.finalize_calls += 1
        self._initialized = False


@pytest.fixture
def stub_gmsh(monkeypatch: pytest.MonkeyPatch) -> Iterator[_StubGmshModule]:
    stub = _StubGmshModule()
    monkeypatch.setattr(
        _gmsh.util, "find_spec", lambda name: object() if name == "gmsh" else None
    )
    monkeypatch.setattr(
        _gmsh, "import_module", lambda name: stub if name == "gmsh" else None
    )
    yield stub
    assert not _gmsh._GMSH_LOCK.locked()


def test_gmsh_session_lock_cleanup_and_intra_session_serialization(
    stub_gmsh: _StubGmshModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GmshProvider()

    # 1. If _CadImportCache.__init__ raises, finalize() runs and _GMSH_LOCK is released.
    def _boom_cache(capacity: int) -> Any:
        raise RuntimeError(f"cache init failed for {capacity}")

    monkeypatch.setattr(_gmsh, "_CadImportCache", _boom_cache)
    with pytest.raises(RuntimeError, match="cache init failed"):
        GmshSession(provider)
    assert stub_gmsh.initialize_calls == 1
    assert stub_gmsh.finalize_calls == 1
    assert not _gmsh._GMSH_LOCK.locked()

    # Restore real _CadImportCache.
    monkeypatch.setattr(_gmsh, "_CadImportCache", _gmsh_import._CadImportCache)

    # 2. If _imports.close() raises during session.close(), _GMSH_LOCK is still released.
    session = GmshSession(provider)
    monkeypatch.setattr(
        session._imports,
        "close",
        lambda: (_ for _ in ()).throw(RuntimeError("close boom")),
    )
    with pytest.raises(RuntimeError, match="close boom"):
        session.close()
    assert not _gmsh._GMSH_LOCK.locked()
    assert session.closed

    # 3. Concurrent execute() calls on the same session are serialized by _session_lock.
    surface = _unit_tet_surface()
    remesh_spec = SurfaceRemeshingSpec(_surface_spec(surface), surface.mesh.mesh_id)
    plan = provider.plan(surface, remesh_spec, reconstruction=_reconstruction())
    assert isinstance(plan, GmshRemeshingPlan)
    certified = certify_cell_mesh(surface.mesh, _SI)

    active = 0
    max_active = 0
    guard = threading.Lock()

    def _slow_remesh(*_args: Any) -> CellMeshingResult:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return certified

    monkeypatch.setattr(_gmsh, "_execute_remesh", _slow_remesh)
    with GmshSession(provider) as shared:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(shared.execute, plan)
            f2 = pool.submit(shared.execute, plan)
            assert f1.result().audit.passed
            assert f2.result().audit.passed
    assert max_active == 1


def test_gmsh_options_reset_between_operations(
    stub_gmsh: _StubGmshModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = GmshProvider()
    box = _tessellated_box()
    brep_plan = provider.plan(box, _surface_spec(box))
    surface = _unit_tet_surface()
    remesh_plan = provider.plan(
        surface,
        SurfaceRemeshingSpec(_surface_spec(surface), surface.mesh.mesh_id),
        reconstruction=_reconstruction(),
    )
    assert isinstance(brep_plan, GmshMeshingPlan)
    assert isinstance(remesh_plan, GmshRemeshingPlan)
    certified = certify_cell_mesh(surface.mesh, _SI)
    observed_in_remesh: dict[str, float] = {}

    def _dirty_brep(gmsh_mod: Any, *_args: Any) -> CellMeshingResult:
        gmsh_mod.option.setNumber("Mesh.Renumber", 0.0)
        gmsh_mod.option.setNumber("Mesh.OptimizeNetgen", 1.0)
        return certified

    def _inspect_remesh(gmsh_mod: Any, *_args: Any) -> CellMeshingResult:
        observed_in_remesh["Mesh.Renumber"] = gmsh_mod.options_state["Mesh.Renumber"]
        observed_in_remesh["Mesh.OptimizeNetgen"] = gmsh_mod.options_state[
            "Mesh.OptimizeNetgen"
        ]
        return certified

    monkeypatch.setattr(_gmsh, "_execute_brep", _dirty_brep)
    monkeypatch.setattr(_gmsh, "_execute_remesh", _inspect_remesh)

    with GmshSession(provider) as session:
        session.execute(brep_plan)
        assert stub_gmsh.options_state["Mesh.Renumber"] == 1.0
        assert stub_gmsh.options_state["Mesh.OptimizeNetgen"] == 0.0
        session.execute(remesh_plan)

    assert observed_in_remesh == {"Mesh.Renumber": 1.0, "Mesh.OptimizeNetgen": 0.0}


def test_gmsh_remesh_reports_declared_loss_for_surface_semantics(
    stub_gmsh: _StubGmshModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _unit_tet_surface(cell_tags=("inlet", "wall", "wall", "outlet"))
    entity_set_id = base.mesh.entity_set(2).entity_set_id
    cell_ids = np.asarray(base.mesh.entity_set(2).entity_ids, dtype=np.int64)
    selection = SurfaceSelection(
        "inlet-sel", cell_ids[:1], cell_entity_set_id=entity_set_id
    )
    interface = SurfaceInterface(
        "fluid-solid", selection, minus_region="fluid", plus_region="solid"
    )
    rich_surface = SurfaceModel(
        base.mesh, base.metadata, selections=(selection,), interfaces=(interface,)
    )
    provider = GmshProvider()
    remesh_spec = SurfaceRemeshingSpec(
        _surface_spec(rich_surface), rich_surface.mesh.mesh_id
    )
    reconstruction = _reconstruction()
    report = provider.validate(rich_surface, remesh_spec, reconstruction=reconstruction)
    assert report.supported
    joined = " ".join(report.weakened_guarantees)
    assert "selections" in joined and "interfaces" in joined and "cell_tags" in joined

    plan = provider.plan(rich_surface, remesh_spec, reconstruction=reconstruction)
    assert isinstance(plan, GmshRemeshingPlan)
    certified = certify_cell_mesh(base.mesh, _SI)
    monkeypatch.setattr(_gmsh, "_execute_remesh", lambda *_args: certified)

    with GmshSession(provider) as session:
        result = session.execute(plan)

    assert len(result.adapter_reports) == 1
    loss_report = result.adapter_reports[0]
    assert loss_report.status is AdapterStatus.DECLARED_LOSS
    loss_fields = {loss.path: loss for loss in loss_report.losses}
    assert set(loss_fields) == {
        "surface_selections",
        "surface_interfaces",
        "surface_cell_tags",
    }
    assert all(loss.changes_interpretation for loss in loss_fields.values())


# ---------------------------------------------------------------------------
# fTetWild enforces and propagates VolumeMeshingSpec.maximum_deviation
# ---------------------------------------------------------------------------


def test_ftetwild_enforces_and_propagates_maximum_deviation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _unit_tet_surface()
    scope = MeshingScope.whole(source, 2)

    def _vol_spec(max_dev: float | None) -> VolumeMeshingSpec:
        return VolumeMeshingSpec(
            CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
            scope,
            VolumeFillStrategy.SIMPLEX,
            size_controls=(
                UniformSizeControl(scope, 0.5, strength=SizeControlStrength.SOFT),
            ),
            maximum_deviation=max_dev,
            deterministic=False,
        )

    provider = FTetWildProvider(FTetWildOptions(envelope_distance=0.05))
    # 1. Exact zero maximum_deviation is refused in preflight.
    zero_report = provider.validate(source, _vol_spec(0.0))
    assert not zero_report.supported
    assert any("zero maximum_deviation" in item for item in zero_report.unsupported)

    # 2. Positive maximum_deviation < envelope_distance propagates epsilon and enforces audit.
    tight_spec = _vol_spec(0.005)
    tight_report = provider.validate(source, tight_spec)
    assert tight_report.supported
    assert any("maximum_deviation" in item for item in tight_report.weakened_guarantees)

    captured_kwargs: dict[str, Any] = {}
    returned_shift = np.asarray((0.0, 0.0, 0.0), dtype=np.float64)

    class _FakeTetrahedralizer:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.clear()
            captured_kwargs.update(kwargs)

        def set_log_level(self, level: int) -> None:
            return None

        def set_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> None:
            self._vertices = np.asarray(vertices, dtype=np.float64)

        def tetrahedralize(self) -> None:
            return None

        def get_tet_mesh(
            self, **_kwargs: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            pts = (
                np.asarray(
                    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    dtype=np.float64,
                )
                + returned_shift
            )
            tets = np.asarray(((0, 1, 2, 3),), dtype=np.int32)
            return pts, tets, np.zeros(1, dtype=np.int32)

    fake_mod = types.SimpleNamespace(
        __version__="0.3.0-stub",
        Tetrahedralizer=_FakeTetrahedralizer,
    )
    monkeypatch.setattr(
        _ftetwild,
        "import_module",
        lambda name: fake_mod if name == "wildmeshing" else None,
    )
    monkeypatch.setattr(
        _ftetwild.metadata,
        "version",
        lambda name: "0.4.1-stub" if name == "wildmeshing" else "0.0.0",
    )

    # Exact tet passes and records requested_maximum_deviation & propagated epsilon.
    result = provider.plan(source, tight_spec).execute()
    diagonal = math.sqrt(3.0)
    assert captured_kwargs["epsilon"] == pytest.approx(0.005 / diagonal, rel=1e-12)
    assert dict(result.compliance.requested)[
        "requested_maximum_deviation"
    ] == pytest.approx(0.005)

    # Perturbed tet deviates by 0.02 (> 0.005 maximum_deviation, though < 0.05 envelope_distance)
    # -> MUST fail with COMPLIANCE_FAILED!
    returned_shift = np.asarray((0.02, 0.0, 0.0), dtype=np.float64)
    with pytest.raises(MeshingFailure, match="envelope") as err:
        provider.plan(source, tight_spec).execute()
    assert err.value.category is MeshingFailureCategory.COMPLIANCE_FAILED


# ---------------------------------------------------------------------------
# TIOGA organization rebinding, IBLANK == 0 rejection, and session IDs
# ---------------------------------------------------------------------------


def test_tioga_moved_part_rebinds_organization_scopes() -> None:
    base_part = _hex_part("rotor")
    mesh = _part_mesh(base_part)
    cell_ids = np.asarray(mesh.entity_set(3).entity_ids, dtype=np.int64)
    face_ids = np.asarray(mesh.entity_set(2).entity_ids, dtype=np.int64)
    vertex_ids = np.asarray(mesh.entity_set(0).entity_ids, dtype=np.int64)

    zone = MeshZone("fluid", MeshZoneRole.REGION, _mesh_scope(mesh, 3, cell_ids))
    patch = MeshPatch(
        "wall",
        _mesh_scope(mesh, 2, face_ids[:1]),
        adjacent_zone_ids=(zone.zone_id,),
    )
    label = MeshLabel("marked", _mesh_scope(mesh, 3, cell_ids))
    attr = MeshAttribute(
        "pressure",
        MeshAttributeRole.USER,
        _mesh_scope(mesh, 0, vertex_ids),
        np.ones(vertex_ids.size, dtype=np.float64),
    )
    rich_part = MeshPart(
        "rotor",
        certify_cell_mesh(
            mesh,
            _SI,
            zones=(zone,),
            patches=(patch,),
            labels=(label,),
            attributes=(attr,),
        ),
    )
    moved_points = np.asarray(mesh.coordinates, dtype=np.float64) + np.asarray(
        (0.5, -0.25, 0.1), dtype=np.float64
    )
    moved = _tioga._moved_part(rich_part, moved_points)
    carrier = moved.carrier
    assert isinstance(carrier, CellMeshingResult)
    assert carrier.audit.passed
    assert carrier.mesh.numeric_version != mesh.numeric_version
    assert len(carrier.zones) == 1
    assert len(carrier.patches) == 1
    assert len(carrier.labels) == 1
    assert len(carrier.attributes) == 1

    rebound_zone = carrier.zones[0]
    rebound_patch = carrier.patches[0]
    rebound_label = carrier.labels[0]
    rebound_attr = carrier.attributes[0]
    assert rebound_zone.scope.source_revision == carrier.mesh.numeric_version
    assert rebound_patch.scope.source_revision == carrier.mesh.numeric_version
    assert rebound_label.scope.source_revision == carrier.mesh.numeric_version
    assert rebound_attr.scope.source_revision == carrier.mesh.numeric_version
    assert rebound_patch.adjacent_zone_ids == (rebound_zone.zone_id,)
    assert rebound_zone.zone_id != zone.zone_id


def test_tioga_assembly_outputs_rejects_hole_and_active_mandatory_overset() -> None:
    donor = _hex_part("donor", origin=(0.0, 0.0, 0.0), vertex_base=10, cell_base=100)
    receptor = _hex_part(
        "receptor", origin=(0.25, 0.25, 0.25), vertex_base=50, cell_base=200
    )
    parts = (donor, receptor)
    receptor_vids = np.asarray(_part_mesh(receptor).vertex_global_ids, dtype=np.int64)
    mandatory_node = receptor_vids[:1]
    registration = TiogaRegistration(
        "session-1",
        "identity-1",
        1,
        1,
        ("donor", "receptor"),
        (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)),
        (np.zeros(0, dtype=np.int64), mandatory_node),
    )

    def _make_call(
        receptor_iblank0: int, *, with_donor: bool = False
    ) -> NativeWorkerCall:
        node_iblank = np.ones(16, dtype=np.int32)
        node_iblank[8] = receptor_iblank0
        if with_donor:
            # Corner 0 of receptor is (0.25, 0.25, 0.25) inside donor unit cube [0,1]^3.
            # Trilinear weights for (0.25, 0.25, 0.25) on hex corners:
            u, v, w = 0.25, 0.25, 0.25
            weights = np.asarray(
                (
                    (1 - u) * (1 - v) * (1 - w),
                    u * (1 - v) * (1 - w),
                    u * v * (1 - w),
                    (1 - u) * v * (1 - w),
                    (1 - u) * (1 - v) * w,
                    u * (1 - v) * w,
                    u * v * w,
                    (1 - u) * v * w,
                ),
                dtype=np.float64,
            )
            donor_parts = np.asarray((0,), dtype=np.int64)
            receptor_parts = np.asarray((1,), dtype=np.int64)
            receptor_nodes = np.asarray((0,), dtype=np.int64)
            donor_cells = np.asarray((0,), dtype=np.int64)
            stencil_offsets = np.asarray((0, 8), dtype=np.int64)
            stencil_nodes = np.arange(8, dtype=np.int64)
            stencil_weights = weights
        else:
            donor_parts = np.zeros(0, dtype=np.int64)
            receptor_parts = np.zeros(0, dtype=np.int64)
            receptor_nodes = np.zeros(0, dtype=np.int64)
            donor_cells = np.zeros(0, dtype=np.int64)
            stencil_offsets = np.zeros(1, dtype=np.int64)
            stencil_nodes = np.zeros(0, dtype=np.int64)
            stencil_weights = np.zeros(0, dtype=np.float64)
        rank0 = {
            "parts": np.asarray((0, 1), dtype=np.int64),
            "node_iblank": node_iblank,
            "cell_iblank": np.ones(2, dtype=np.int32),
            "donor_parts": donor_parts,
            "receptor_parts": receptor_parts,
            "receptor_nodes": receptor_nodes,
            "donor_cells": donor_cells,
            "stencil_offsets": stencil_offsets,
            "stencil_nodes": stencil_nodes,
            "stencil_weights": stencil_weights,
        }
        return NativeWorkerCall(
            operation="register",
            sequence=1,
            result={"registration": 1, "state": 1},
            arrays={},
            parts={"rank-0": rank0},
            evidence={"session_id": "session-1"},
        )

    options = TiogaOptions()
    # IBLANK == 0 (hole) on mandatory overset node MUST fail with CONVERSION_FAILED.
    with pytest.raises(MeshingFailure, match="mandatory overset") as hole_err:
        _tioga._assembly_outputs(_make_call(0), parts, registration, options)
    assert hole_err.value.category is MeshingFailureCategory.CONVERSION_FAILED

    # IBLANK == 1 (active orphan) on mandatory overset node MUST fail with CONVERSION_FAILED.
    with pytest.raises(MeshingFailure, match="mandatory overset") as orphan_err:
        _tioga._assembly_outputs(_make_call(1), parts, registration, options)
    assert orphan_err.value.category is MeshingFailureCategory.CONVERSION_FAILED

    # IBLANK == -1 with valid donor stencil succeeds.
    blanking, links, evidence = _tioga._assembly_outputs(
        _make_call(-1, with_donor=True), parts, registration, options
    )
    assert len(blanking) == 2 and len(links) == 1 and len(evidence) == 1


@posix_worker
def test_tioga_stale_session_and_closed_worker_refused_without_relaunch(
    tmp_path: Path,
) -> None:
    log = tmp_path / "tioga_session.jsonl"
    worker = _fake_tioga_worker(tmp_path, log)
    assembly = MeshAssembly((_hex_part("bg"), _hex_part("body", origin=(0.2, 0.0, 0.0))))
    moved_coords = np.asarray(
        _part_mesh(assembly.part("body")).coordinates, dtype=np.float64
    ) + np.asarray((0.1, 0.0, 0.0), dtype=np.float64)

    with TiogaProvider(TiogaOptions(executable=str(worker))) as provider:
        first = provider.execute(assembly)
        assert provider.worker.launches == 1

        # Close and attempt move() -> must fail WITHOUT spawning a replacement worker.
        provider.close()
        with pytest.raises(MeshingFailure, match="no longer active") as closed_err:
            provider.move(first, {"body": moved_coords})
        assert closed_err.value.category is MeshingFailureCategory.INVALID_SPECIFICATION
        assert provider.worker.launches == 1

        # Re-execute starts a new session with identical (registration=1, state=1)
        # but a different non-reused session_id -> moving `first` must be refused!
        second = provider.execute(assembly)
        assert provider.worker.launches == 2
        assert second.registration.registration == first.registration.registration
        assert second.registration.state == first.registration.state
        assert second.registration.session_id != first.registration.session_id
        with pytest.raises(MeshingFailure, match="no longer active") as stale_err:
            provider.move(first, {"body": moved_coords})
        assert stale_err.value.category is MeshingFailureCategory.INVALID_SPECIFICATION
        assert provider.worker.launches == 2


# ---------------------------------------------------------------------------
# Call-exhausted worker identity attribution (MMG, TIOGA, VoroCrust, Omega_h)
# ---------------------------------------------------------------------------


@posix_worker
def test_call_exhausted_worker_identity_attribution(tmp_path: Path) -> None:
    one_call_policy = NativeWorkerPolicy(maximum_calls=1)

    # 1. MMG
    mmg_worker = _fake_mmg_worker(tmp_path)
    square = certify_cell_mesh(_unit_square_mesh(), _SI)
    with MmgProvider(executable=mmg_worker, policy=one_call_policy) as mmg_provider:
        mmg_r1 = mmg_provider.adapt(square)
        assert mmg_provider.worker.launches == 1
        mmg_r2 = mmg_provider.adapt(square)
        assert mmg_provider.worker.launches == 2
    assert mmg_r1.session.session_id != mmg_r2.session.session_id

    # 2. TIOGA
    tg_worker = _fake_tioga_worker(tmp_path, tmp_path / "tg_session_reuse.jsonl")
    assembly = MeshAssembly((_hex_part("bg"), _hex_part("body", origin=(0.2, 0.0, 0.0))))
    with TiogaProvider(
        TiogaOptions(executable=str(tg_worker)), policy=one_call_policy
    ) as tg_provider:
        tg_r1 = tg_provider.execute(assembly)
        assert tg_provider.worker.launches == 1
        tg_r2 = tg_provider.execute(assembly)
        assert tg_provider.worker.launches == 2
    assert tg_r1.registration.session_id != tg_r2.registration.session_id

    # 3. VoroCrust
    vc_sampler = _fake_vorocrust_sampler(tmp_path, mode="ok")
    vc_worker = _fake_vorocrust_worker(tmp_path, tmp_path / "vc_session_reuse.jsonl")
    cube = _unit_cube_surface()
    with VoroCrustProvider(vc_sampler, vc_worker, policy=one_call_policy) as vc_provider:
        vc_r1 = vc_provider.execute(cube, VoroCrustOptions(1.0))
        assert vc_provider.worker.launches == 1
        vc_r2 = vc_provider.execute(cube, VoroCrustOptions(1.0))
        assert vc_provider.worker.launches == 2
    assert (
        dict(vc_r1.provenance.resource_ids)["worker_session"]
        != dict(vc_r2.provenance.resource_ids)["worker_session"]
    )

    # 4. Omega_h
    oh_worker = _fake_omega_h_worker(tmp_path, tmp_path / "oh_session_reuse.jsonl")
    metric = _uniform_2d_metric(square.mesh)
    with OmegaHProvider(oh_worker, policy=one_call_policy) as oh_provider:
        oh_r1 = oh_provider.execute(square, metric)
        assert oh_provider.worker(1).launches == 1
        oh_r2 = oh_provider.execute(square, metric)
        assert oh_provider.worker(1).launches == 2
    assert oh_r1.evidence.session_id != oh_r2.evidence.session_id


# ---------------------------------------------------------------------------
# VoroCrust sampler bounds, provenance digests, and shifted volume
# ---------------------------------------------------------------------------


@posix_worker
def test_vorocrust_sampler_bounds_and_provenance(tmp_path: Path) -> None:
    cube = _unit_cube_surface()
    vc_worker = _fake_vorocrust_worker(tmp_path, tmp_path / "vc_sampler_bounds.jsonl")

    # 1. require_native_output_preallocation=True fails closed with UNSUPPORTED_CAPABILITY.
    ok_sampler = _fake_vorocrust_sampler(tmp_path, mode="ok")
    with VoroCrustProvider(ok_sampler, vc_worker) as provider:
        with pytest.raises(MeshingFailure, match="preallocator") as prealloc_err:
            provider.execute(
                cube,
                VoroCrustOptions(1.0, require_native_output_preallocation=True),
            )
    assert prealloc_err.value.category is MeshingFailureCategory.UNSUPPORTED_CAPABILITY

    # 2. Stalled sampler times out under policy.operation_timeout_seconds.
    slow_sampler = _fake_vorocrust_sampler(tmp_path, mode="sleep")
    with VoroCrustProvider(
        slow_sampler,
        vc_worker,
        policy=NativeWorkerPolicy(operation_timeout_seconds=0.25),
    ) as provider:
        with pytest.raises(
            MeshingFailure, match="operation_timeout_seconds"
        ) as timeout_err:
            provider.execute(cube, VoroCrustOptions(1.0))
    assert timeout_err.value.category is MeshingFailureCategory.TIMED_OUT

    # 3. Verbose sampler exceeding maximum_log_bytes fails with RESOURCE_EXHAUSTED.
    noisy_sampler = _fake_vorocrust_sampler(tmp_path, mode="noisy")
    with VoroCrustProvider(
        noisy_sampler,
        vc_worker,
        policy=NativeWorkerPolicy(maximum_log_bytes=2048),
    ) as provider:
        with pytest.raises(MeshingFailure, match="maximum_log_bytes") as log_err:
            provider.execute(cube, VoroCrustOptions(1.0))
    assert log_err.value.category is MeshingFailureCategory.RESOURCE_EXHAUSTED

    # 4. Oversized seeds.csv exceeding maximum_input_exchange_bytes fails with RESOURCE_EXHAUSTED.
    huge_sampler = _fake_vorocrust_sampler(tmp_path, mode="huge_seeds")
    with VoroCrustProvider(
        huge_sampler,
        vc_worker,
        policy=NativeWorkerPolicy(maximum_input_exchange_bytes=256),
    ) as provider:
        with pytest.raises(MeshingFailure, match="seeds.csv") as seeds_err:
            provider.execute(cube, VoroCrustOptions(1.0))
    assert seeds_err.value.category is MeshingFailureCategory.RESOURCE_EXHAUSTED

    # 5. Successful run captures executable and seeds SHA-256 digests and limit flags.
    with VoroCrustProvider(ok_sampler, vc_worker) as provider:
        result = provider.execute(cube, VoroCrustOptions(1.0))
    payload = dict(json.loads(result.provenance.content_json)["items"])
    expected_exec_sha = hashlib.sha256(ok_sampler.read_bytes()).hexdigest()
    assert payload["sampler_executable"] == ok_sampler.name
    assert payload["sampler_executable_sha256"] == expected_exec_sha
    assert len(str(payload["sampler_seeds_sha256"])) == 64
    assert payload["exchange_size_limits_enforced"] is True
    assert payload["native_output_preallocation_enforced"] is False


def test_vorocrust_shifted_closed_surface_volume_accuracy() -> None:
    offset = float(2**27)
    base_points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    outward_faces = np.asarray(
        ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)), dtype=np.int64
    )
    shifted_points = base_points + np.asarray((offset, offset, offset), dtype=np.float64)

    volume = _vorocrust._closed_surface_volume(shifted_points, outward_faces)
    assert volume == pytest.approx(1.0 / 6.0, rel=1e-12, abs=0.0)

    inverted_faces = outward_faces[:, (0, 2, 1)]
    inverted = _vorocrust._closed_surface_volume(shifted_points, inverted_faces)
    assert inverted == pytest.approx(-1.0 / 6.0, rel=1e-12, abs=0.0)

    # Two disconnected closed components at widely separated large offsets.
    points_two = np.concatenate(
        (
            base_points + np.asarray((offset, 0.0, 0.0), dtype=np.float64),
            base_points + np.asarray((-offset, offset, 0.0), dtype=np.float64),
        ),
        axis=0,
    )
    faces_two = np.concatenate((outward_faces, outward_faces + 4), axis=0)
    assert _vorocrust._closed_surface_volume(points_two, faces_two) == pytest.approx(
        2.0 / 6.0, rel=1e-12, abs=0.0
    )


# ---------------------------------------------------------------------------
# ManifoldProvider rejects complex vertex properties explicitly
# ---------------------------------------------------------------------------


def test_manifold_refuses_complex_vertex_properties() -> None:
    left = _unit_tet_surface()
    right = _unit_tet_surface(shift=(0.25, 0.0, 0.0))
    n_vertices = left.mesh.coordinates.shape[0]

    complex_left = np.ones(n_vertices, dtype=np.complex128) + 1j
    complex_right = np.ones(n_vertices, dtype=np.complex128) - 1j
    with pytest.raises(TypeError, match="real-valued"):
        _manifold._vertex_property_columns(
            (left, right), {"phase": (complex_left, complex_right)}
        )

    # Boolean / object dtypes are also refused; real float64/int64 succeed cleanly.
    with pytest.raises(TypeError, match="real-valued"):
        _manifold._vertex_property_columns(
            (left, right),
            {
                "mask": (
                    np.ones(n_vertices, dtype=np.bool_),
                    np.zeros(n_vertices, dtype=np.bool_),
                )
            },
        )

    names, shapes, blocks = _manifold._vertex_property_columns(
        (left, right),
        {
            "temperature": (
                np.arange(n_vertices, dtype=np.float64),
                np.arange(n_vertices, dtype=np.int64),
            )
        },
    )
    assert names == ("temperature",)
    assert shapes == ((),)
    assert len(blocks) == 2 and blocks[0].dtype == np.float64
