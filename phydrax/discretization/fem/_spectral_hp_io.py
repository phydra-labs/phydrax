#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._array_archive import read_array_archive, write_array_archive
from ..._external_resource import (
    content_source_identity,
    open_bounded_resource,
    ResourceLimits,
)
from ..._fingerprint import canonical_fingerprint
from ..._mesh_file_profiles import resolve_mesh_file_profile
from ..._publication import publish_bytes
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...interchange._mesh_table import (
    decode_native_mesh_bytes,
    encode_native_mesh_bytes,
    NativeCellBlock,
    NativeMeshData,
)
from ...typing import checked
from .._cell_complex import (
    PolygonalConnectivity,
    PolyhedralConnectivity,
    TetrahedralConnectivity,
)
from .._cell_geometry import CellGeometrySpec
from .._cell_mesh import CellBlock, CellMesh
from .._cell_ordering import MESHIO_CELL_TYPES, reference_node_permutation
from .._hexahedral import HexahedralConnectivity
from ._hp_runtime import FiniteElementHPEpoch
from ._mortar import FiniteElementMortarMetricData, FiniteElementMortarPlan
from ._reference import lagrange_element


class PersistentSemanticCache(StrictModule, NonTrainableState):
    directory: str = eqx.field(static=True)

    def __init__(self, directory: str | Path, /) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.directory = str(path)

    def store(
        self,
        semantic_id: str,
        arrays: Mapping[str, ArrayLike],
        metadata: Mapping[str, object],
        /,
    ) -> Path:
        identifier = str(semantic_id)
        if not identifier:
            raise ValueError("Semantic cache identity must be non-empty.")
        path = Path(self.directory) / f"{identifier}.phxcache"
        payload = {str(name): np.asarray(value) for name, value in arrays.items()}
        write_array_archive(
            path,
            manifest={
                "kind": "persistent-semantic-cache",
                "semantic_id": identifier,
                "metadata": dict(metadata),
            },
            arrays=payload,
        )
        return path

    def load(self, semantic_id: str, /) -> tuple[dict[str, Array], dict[str, object]]:
        path = Path(self.directory) / f"{semantic_id}.phxcache"
        manifest, payload = read_array_archive(path)
        if (
            manifest.get("kind") != "persistent-semantic-cache"
            or manifest.get("semantic_id") != str(semantic_id)
            or not isinstance(manifest.get("metadata"), dict)
        ):
            raise ValueError("Persistent semantic cache identity is invalid.")
        arrays = {name: jnp.asarray(value) for name, value in payload.items()}
        return arrays, dict(manifest["metadata"])


class FusedMortarAction(StrictModule, NonTrainableState):
    mortar: FiniteElementMortarPlan

    def apply(
        self,
        left: ArrayLike,
        right: ArrayLike,
        metric: FiniteElementMortarMetricData,
        flux: Callable,
        /,
    ) -> tuple[Array, Array]:
        left_q = self.mortar.interpolate_left(left)
        right_q = self.mortar.interpolate_right(right)
        normal = metric.owner_scaled_normals / jnp.linalg.norm(
            metric.owner_scaled_normals, axis=-1, keepdims=True
        )
        numerical_flux = flux(left_q, right_q, metric.physical_coordinates, normal)
        return self.mortar.conservative_flux_contributions(numerical_flux, metric)


class FusedTensorTransfer(StrictModule, NonTrainableState):
    factors: tuple[Array, ...]

    def __init__(self, factors: Sequence[ArrayLike], /) -> None:
        factors_ = tuple(jnp.asarray(value) for value in factors)
        if not factors_ or any(value.ndim != 2 for value in factors_):
            raise ValueError("Fused tensor transfers require rank-2 axis factors.")
        self.factors = factors_

    def apply(self, values: ArrayLike, /) -> Array:
        result = jnp.asarray(values)
        for axis, factor in enumerate(self.factors):
            result = jnp.moveaxis(result, axis, 0)
            result = ein.contract("ij,j...->i...", factor, result)
            result = jnp.moveaxis(result, 0, axis)
        return result

    def pullback(self, dual: ArrayLike, /) -> Array:
        result = jnp.asarray(dual)
        for axis in reversed(range(len(self.factors))):
            result = jnp.moveaxis(result, axis, 0)
            result = ein.contract("ji,j...->i...", self.factors[axis], result)
            result = jnp.moveaxis(result, 0, axis)
        return result


class HPMixedPrecisionPolicy(StrictModule, NonTrainableState):
    storage_dtype: str = eqx.field(static=True)
    compute_dtype: str = eqx.field(static=True)
    accumulation_dtype: str = eqx.field(static=True)

    def __init__(
        self, storage_dtype: str, compute_dtype: str, accumulation_dtype: str, /
    ) -> None:
        dtypes = tuple(
            np.dtype(value)
            for value in (storage_dtype, compute_dtype, accumulation_dtype)
        )
        if any(not np.issubdtype(value, np.inexact) for value in dtypes):
            raise ValueError("hp mixed precision requires inexact dtypes.")
        if (
            dtypes[2].itemsize < dtypes[1].itemsize
            or dtypes[1].itemsize < dtypes[0].itemsize
        ):
            raise ValueError(
                "hp precision must not narrow from storage to compute to accumulation."
            )
        self.storage_dtype, self.compute_dtype, self.accumulation_dtype = tuple(
            value.name for value in dtypes
        )


class HPWorksetMemoryPlan(StrictModule, NonTrainableState):
    entity_bytes: int = eqx.field(static=True)
    capacity: int = eqx.field(static=True)
    planned_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        local_widths: Sequence[int],
        component_count: int,
        dtype: str,
        maximum_bytes: int,
        /,
    ) -> None:
        widths = tuple(local_widths)
        components = int(component_count)
        budget = int(maximum_bytes)
        if not widths or min(widths) <= 0 or components <= 0 or budget <= 0:
            raise ValueError("Workset width, components, or memory budget is invalid.")
        entity_bytes = sum(widths) * components * np.dtype(dtype).itemsize
        capacity = budget // entity_bytes
        if capacity < 1:
            raise ValueError("Memory budget cannot hold one hp workset entity.")
        self.entity_bytes = entity_bytes
        self.capacity = capacity
        self.planned_bytes = capacity * entity_bytes


def write_adaptive_vtk(
    path: str | Path,
    epoch: FiniteElementHPEpoch,
    point_values: ArrayLike | None = None,
    /,
) -> None:
    mesh = epoch.mesh
    points = np.asarray(mesh.coordinates)
    cell_types = {
        "triangle": "triangle",
        "quadrilateral": "quad",
        "tetrahedron": "tetra",
        "hexahedron": "hexahedron",
    }
    cells = tuple(
        NativeCellBlock(
            cell_types[block.cell_kind], np.asarray(block.vertices, dtype=np.int32)
        )
        for block in mesh.blocks
    )
    point_data: dict[str, np.ndarray] = {}
    if point_values is not None:
        values = np.asarray(point_values)
        if values.shape not in ((points.shape[0],), (points.shape[0], 1)):
            raise ValueError("Adaptive VTK point values must be scalar point data.")
        point_data["field"] = values.reshape((points.shape[0],))
    destination = Path(path).expanduser().absolute()
    profile = resolve_mesh_file_profile(destination, None, direction="write")
    if profile.profile_id not in {"vtk", "vtu"}:
        raise ValueError("Adaptive VTK export requires .vtk or .vtu.")
    target = NativeMeshData(points=points, cells=cells, point_data=point_data)
    payload = encode_native_mesh_bytes(target, profile.profile_id)
    decoded = decode_native_mesh_bytes(payload, profile.profile_id)
    decoded_points = np.asarray(decoded.points)
    if decoded_points.shape[1] > points.shape[1] and np.all(
        decoded_points[:, points.shape[1] :] == 0
    ):
        decoded_points = decoded_points[:, : points.shape[1]]
    if not np.array_equal(decoded_points, points):
        raise ValueError("Adaptive VTK codec changed point coordinates.")
    publish_bytes(
        destination,
        payload,
        maximum_bytes=4 * 1024 * 1024 * 1024,
        mode="atomic_replace",
    )


def write_adaptive_xdmf(path: str | Path, epoch: FiniteElementHPEpoch, /) -> None:
    mesh = epoch.mesh
    points = np.asarray(mesh.coordinates)
    cells = np.concatenate(
        tuple(np.asarray(block.vertices, dtype=np.int32) for block in mesh.blocks)
    )
    topology = (
        "Quadrilateral" if epoch.topology.cell_kind == "quadrilateral" else "Hexahedron"
    )
    geometry = "XY" if points.shape[1] == 2 else "XYZ"
    cell_text = " ".join(str(int(value)) for value in cells.reshape(-1))
    point_text = " ".join(str(float(value)) for value in points.reshape(-1))
    content = (
        f'<Xdmf Version="3.0"><Domain><Grid Name="hp">'
        f'<Topology TopologyType="{topology}" NumberOfElements="{cells.shape[0]}">'
        f'<DataItem Dimensions="{cells.shape[0]} {cells.shape[1]}" Format="XML">'
        f"{cell_text}</DataItem></Topology>"
        f'<Geometry GeometryType="{geometry}">'
        f'<DataItem Dimensions="{points.shape[0]} {points.shape[1]}" Format="XML">'
        f"{point_text}</DataItem></Geometry></Grid></Domain></Xdmf>\n"
    )
    publish_bytes(
        path,
        content.encode("utf-8"),
        maximum_bytes=4 * 1024 * 1024 * 1024,
        mode="atomic_replace",
    )


def write_hp_forest(path: str | Path, epoch: FiniteElementHPEpoch, /) -> None:
    topology = epoch.topology
    payload = {
        "cell_kind": topology.cell_kind,
        "epoch_id": epoch.epoch_id,
        "cell_global_ids": np.asarray(topology.cell_global_ids).tolist(),
        "allocated": np.asarray(topology.allocated).tolist(),
        "active": np.asarray(topology.active).tolist(),
        "degrees": np.asarray(topology.cell_degrees).tolist(),
        "root_ids": np.asarray(topology.root_cell_ids).tolist(),
        "path_codes": np.asarray(topology.path_codes).tolist(),
        "levels": np.asarray(topology.levels).tolist(),
        "interface_ids": list(epoch.interfaces.interface_ids),
    }
    content = (json.dumps(payload, allow_nan=False, indent=2) + "\n").encode("utf-8")
    publish_bytes(
        path,
        content,
        maximum_bytes=4 * 1024 * 1024 * 1024,
        mode="atomic_replace",
    )


def _canonical_source_metadata(
    metadata: Mapping[str, object], /
) -> tuple[tuple[str, str], ...]:
    def portable(value: object) -> object:
        if isinstance(value, Mapping):
            return {
                str(key): portable(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            }
        if isinstance(value, np.ndarray):
            return portable(value.tolist())
        if isinstance(value, np.generic):
            return portable(value.item())
        if isinstance(value, (tuple, list)):
            return [portable(item) for item in value]
        if isinstance(value, bytes):
            return {"bytes_hex": value.hex()}
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise TypeError(
            "Finite-element source metadata must contain portable deterministic values."
        )

    return tuple(
        (
            str(name),
            json.dumps(portable(value), sort_keys=True, separators=(",", ":")),
        )
        for name, value in sorted(metadata.items(), key=lambda pair: str(pair[0]))
    )


def _entity_counts(
    values: Mapping[str, int] | Sequence[tuple[str, int]], /
) -> tuple[tuple[str, int], ...]:
    items = values.items() if isinstance(values, Mapping) else values
    normalized = tuple(sorted((str(name), int(count)) for name, count in items))
    if any(not name or count < 0 for name, count in normalized):
        raise ValueError("Import entity counts must be named and non-negative.")
    return normalized


def _group_values(
    groups: Mapping[str, Sequence[int]], /
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple(
        sorted(
            (
                str(name),
                tuple(sorted(int(value) for value in entities)),
            )
            for name, entities in groups.items()
        )
    )


def _named_group(
    groups: tuple[tuple[str, tuple[int, ...]], ...], name: str, kind: str, /
) -> tuple[int, ...]:
    requested = str(name)
    for group_name, entities in groups:
        if group_name == requested:
            return entities
    raise ValueError(f"Unknown imported {kind} group {requested!r}.")


class FiniteElementMeshImportReport(StrictModule, NonTrainableState):
    block_names: tuple[str, ...] = eqx.field(static=True)
    cell_kinds: tuple[str, ...] = eqx.field(static=True)
    geometry_orders: tuple[int, ...] = eqx.field(static=True)
    volume_names: tuple[str, ...] = eqx.field(static=True)
    boundary_names: tuple[str, ...] = eqx.field(static=True)
    coordinate_count: int = eqx.field(static=True)
    curved: bool = eqx.field(static=True)
    source_path: str = eqx.field(static=True)
    source_format: str = eqx.field(static=True)
    source_metadata: tuple[tuple[str, str], ...] = eqx.field(static=True)
    lossy: bool = eqx.field(static=True)
    losses: tuple[str, ...] = eqx.field(static=True)
    source_entity_counts: tuple[tuple[str, int], ...] = eqx.field(static=True)
    imported_entity_counts: tuple[tuple[str, int], ...] = eqx.field(static=True)
    dropped_entity_counts: tuple[tuple[str, int], ...] = eqx.field(static=True)
    report_id: str = eqx.field(static=True)

    def __init__(
        self,
        block_names: Sequence[str],
        cell_kinds: Sequence[str],
        geometry_orders: Sequence[int],
        boundary_names: Sequence[str],
        coordinate_count: int,
        /,
        *,
        volume_names: Sequence[str] = (),
        source_path: str = "",
        source_format: str = "",
        source_metadata: Mapping[str, object] | Sequence[tuple[str, str]] = (),
        losses: Sequence[str] = (),
        source_entity_counts: Mapping[str, int] | Sequence[tuple[str, int]] = (),
        imported_entity_counts: Mapping[str, int] | Sequence[tuple[str, int]] = (),
        dropped_entity_counts: Mapping[str, int] | Sequence[tuple[str, int]] = (),
    ) -> None:
        names = tuple(str(value) for value in block_names)
        kinds = tuple(str(value) for value in cell_kinds)
        orders = tuple(geometry_orders)
        volumes = tuple(sorted(str(value) for value in volume_names))
        boundaries = tuple(sorted(str(value) for value in boundary_names))
        path = str(source_path)
        format_ = str(source_format).lower()
        metadata = (
            _canonical_source_metadata(source_metadata)
            if isinstance(source_metadata, Mapping)
            else tuple(sorted((str(name), str(value)) for name, value in source_metadata))
        )
        losses_ = tuple(sorted(set(str(value) for value in losses)))
        source_counts = _entity_counts(source_entity_counts)
        imported_counts = _entity_counts(imported_entity_counts)
        dropped_counts = _entity_counts(dropped_entity_counts)
        if (
            not names
            or len(names) != len(kinds)
            or len(names) != len(orders)
            or any(value < 1 for value in orders)
            or int(coordinate_count) <= 0
            or any(not value for value in (*volumes, *boundaries, *losses_))
            or any(not key for key, _value in metadata)
        ):
            raise ValueError("Finite-element mesh import report is inconsistent.")
        source_by_name = dict(source_counts)
        imported_by_name = dict(imported_counts)
        dropped_by_name = dict(dropped_counts)
        count_names = (
            source_by_name.keys() | imported_by_name.keys() | dropped_by_name.keys()
        )
        if any(
            source_by_name.get(name, 0)
            != imported_by_name.get(name, 0) + dropped_by_name.get(name, 0)
            for name in count_names
        ) or (any(dropped_by_name.values()) and not losses_):
            raise ValueError(
                "Finite-element import entity loss accounting is inconsistent."
            )
        self.block_names = names
        self.cell_kinds = kinds
        self.geometry_orders = orders
        self.volume_names = volumes
        self.boundary_names = boundaries
        self.coordinate_count = int(coordinate_count)
        self.curved = any(value > 1 for value in orders)
        self.source_path = path
        self.source_format = format_
        self.source_metadata = metadata
        self.lossy = bool(losses_)
        self.losses = losses_
        self.source_entity_counts = source_counts
        self.imported_entity_counts = imported_counts
        self.dropped_entity_counts = dropped_counts
        self.report_id = canonical_fingerprint(
            {
                "kind": "finite-element-mesh-import-report",
                "blocks": names,
                "cell_kinds": kinds,
                "geometry_orders": orders,
                "volumes": volumes,
                "boundaries": boundaries,
                "coordinate_count": int(coordinate_count),
                "source_format": format_,
                "source_metadata": metadata,
                "losses": losses_,
                "source_entity_counts": source_counts,
                "imported_entity_counts": imported_counts,
                "dropped_entity_counts": dropped_counts,
            }
        )


class FiniteElementMeshImport(StrictModule, NonTrainableState):
    mesh: CellMesh
    coordinate_spec: CellGeometrySpec
    volume_groups: tuple[tuple[str, tuple[int, ...]], ...] = eqx.field(static=True)
    boundary_groups: tuple[tuple[str, tuple[int, ...]], ...] = eqx.field(static=True)
    report: FiniteElementMeshImportReport
    import_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        mesh: CellMesh,
        coordinate_spec: CellGeometrySpec,
        boundary_groups: Mapping[str, Sequence[int]],
        report: FiniteElementMeshImportReport,
        /,
        *,
        volume_groups: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        volumes = _group_values({} if volume_groups is None else volume_groups)
        boundaries = _group_values(boundary_groups)
        if (
            report.block_names != tuple(block.name for block in mesh.blocks)
            or report.cell_kinds != tuple(block.cell_kind for block in mesh.blocks)
            or report.volume_names != tuple(name for name, _entities in volumes)
            or report.boundary_names != tuple(name for name, _entities in boundaries)
        ):
            raise ValueError("Imported entity groups do not match the import report.")
        if any(
            not name or not entities or len(set(entities)) != len(entities)
            for name, entities in (*volumes, *boundaries)
        ):
            raise ValueError("Imported entity groups must be nonempty and unique.")
        cell_count = sum(block.cell_count for block in mesh.blocks)
        facet_count = mesh.topology.entity_sets[mesh.topological_dimension - 1].count
        if any(
            value < 0 or value >= cell_count
            for _name, entities in volumes
            for value in entities
        ):
            raise ValueError("Imported volume group contains an invalid cell index.")
        if any(
            value < 0 or value >= facet_count
            for _name, entities in boundaries
            for value in entities
        ):
            raise ValueError("Imported boundary group contains an invalid facet index.")
        self.mesh = mesh
        self.coordinate_spec = coordinate_spec
        self.volume_groups = volumes
        self.boundary_groups = boundaries
        self.report = report
        self.import_id = canonical_fingerprint(
            {
                "kind": "finite-element-mesh-import",
                "mesh": mesh.mesh_id,
                "coordinate_spec": coordinate_spec.geometry_layout_id,
                "volumes": volumes,
                "boundaries": boundaries,
                "report": report.report_id,
            }
        )

    def volume_cells(self, name: str, /) -> tuple[int, ...]:
        return _named_group(self.volume_groups, name, "volume")

    def boundary_facets(self, name: str, /) -> tuple[int, ...]:
        return _named_group(self.boundary_groups, name, "boundary")


_VOLUME_CELL_DIMENSIONS = {
    "triangle": 2,
    "quadrilateral": 2,
    "tetrahedron": 3,
    "hexahedron": 3,
    "prism": 3,
    "pyramid": 3,
}


def _geometry_permutation(cell_type: str, cell_kind: str, order: int, /) -> np.ndarray:
    target = np.asarray(lagrange_element(cell_kind, order).reference_nodes)
    return reference_node_permutation(cell_type, target)


def _route_imported_cell_sets(
    mesh: CellMesh,
    topological_dimension: int,
    source: NativeMeshData,
    volume_routes: dict[int, np.ndarray],
    compact: dict[int, int],
    /,
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]], set[tuple[int, int]]]:
    connectivity = mesh.connectivity
    if topological_dimension == 2:
        # CellMesh builds polygonal connectivity for every two-dimensional mesh.
        if not (isinstance(connectivity, PolygonalConnectivity)):
            raise RuntimeError(
                "Internal invariant failed: isinstance(connectivity, PolygonalConnectivity)."
            )
        facet_vertices = np.asarray(connectivity.edges)
        facets_by_key = {
            tuple(sorted(int(value) for value in vertices)): index
            for index, vertices in enumerate(facet_vertices)
        }
    elif isinstance(connectivity, PolyhedralConnectivity):
        offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int32)
        values = np.asarray(connectivity.face_vertex_values, dtype=np.int32)
        facets_by_key = {
            tuple(sorted(int(value) for value in values[int(start) : int(stop)])): index
            for index, (start, stop) in enumerate(
                zip(offsets[:-1], offsets[1:], strict=True)
            )
        }
    else:
        # Other three-dimensional CellMesh connectivity is tetrahedral or hexahedral.
        if not (
            isinstance(connectivity, (TetrahedralConnectivity, HexahedralConnectivity))
        ):
            raise RuntimeError(
                "Internal invariant failed: isinstance(connectivity, (TetrahedralConnectivity, HexahedralConnectivity))."
            )
        facet_vertices = np.asarray(connectivity.faces)
        facets_by_key = {
            tuple(sorted(int(value) for value in vertices)): index
            for index, vertices in enumerate(facet_vertices)
        }
    volume_groups: dict[str, set[int]] = {}
    boundary_groups: dict[str, set[int]] = {}
    selected_source_facets: set[tuple[int, int]] = set()
    for group_name, selections in source.cell_sets.items():
        group = str(group_name)
        selected_volumes = volume_groups.setdefault(group, set())
        selected_facets = boundary_groups.setdefault(group, set())
        for source_index, selected in enumerate(selections):
            if selected is None or len(selected) == 0:
                continue
            selected_indices = np.asarray(selected, dtype=np.int32)
            if source_index in volume_routes:
                selected_volumes.update(
                    int(value) for value in volume_routes[source_index][selected_indices]
                )
                continue
            cell_block = source.cells[source_index]
            boundary_arity = (
                2
                if topological_dimension == 2
                and cell_block.cell_type in ("line", "line3")
                else 3
                if topological_dimension == 3
                and cell_block.cell_type in ("triangle", "triangle6")
                else 4
                if topological_dimension == 3
                and cell_block.cell_type in ("quad", "quad9")
                else 0
            )
            if boundary_arity == 0:
                continue
            for selected_index in selected_indices:
                row = np.asarray(cell_block.data)[int(selected_index)]
                source_vertices = tuple(row[:boundary_arity])
                if any(value not in compact for value in source_vertices):
                    raise ValueError("Boundary group references a non-volume vertex.")
                compact_vertices = tuple(
                    sorted(compact[value] for value in source_vertices)
                )
                if compact_vertices not in facets_by_key:
                    raise ValueError("Boundary group references a non-volume facet.")
                selected_facets.add(facets_by_key[compact_vertices])
                selected_source_facets.add((source_index, int(selected_index)))
    normalized_volumes = {
        name: tuple(sorted(values)) for name, values in volume_groups.items() if values
    }
    normalized_boundaries = {
        name: tuple(sorted(values)) for name, values in boundary_groups.items() if values
    }
    return normalized_volumes, normalized_boundaries, selected_source_facets


def read_finite_element_mesh(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path | None = None,
    maximum_file_bytes: int = 4 * 1024 * 1024 * 1024,
    file_profile: str | None = None,
) -> FiniteElementMeshImport:
    source_path = Path(path).expanduser().absolute()
    root = source_path.parent if trusted_root is None else Path(trusted_root)
    profile = resolve_mesh_file_profile(
        source_path,
        file_profile,
        direction="read",
    )
    if profile.carrier != "single-file":
        raise ValueError("Finite-element mesh import requires a single-file profile.")
    with open_bounded_resource(
        source_path,
        trusted_root=root,
        limits=ResourceLimits(
            maximum_file_bytes,
            64,
            100_000_000,
            1_000_000,
            1024,
        ),
    ) as resource:
        chunks: list[bytes] = []
        while chunk := resource.stream.read(1024 * 1024):
            chunks.append(chunk)
        payload = b"".join(chunks)
        source_id = content_source_identity(
            profile.profile_id, resource.manifest.content_sha256
        )
    source = decode_native_mesh_bytes(payload, profile.profile_id)
    # The shared cell ordering table also lists interval cells; finite-element volume
    # import admits only two- and three-dimensional cell kinds.
    volume_blocks = [
        (source_index, cell_block)
        for source_index, cell_block in enumerate(source.cells)
        if cell_block.cell_type in MESHIO_CELL_TYPES
        and MESHIO_CELL_TYPES[cell_block.cell_type][0] in _VOLUME_CELL_DIMENSIONS
    ]
    if not volume_blocks:
        raise ValueError("Mesh contains no supported finite-element volume cells.")
    topological_dimensions = {
        _VOLUME_CELL_DIMENSIONS[MESHIO_CELL_TYPES[block.cell_type][0]]
        for _index, block in volume_blocks
    }
    if len(topological_dimensions) != 1:
        raise ValueError("Imported volume blocks must share one topological dimension.")
    topological_dimension = topological_dimensions.pop()
    points = np.asarray(source.points, dtype=np.float64)
    ambient_dimension = points.shape[1]
    while ambient_dimension > topological_dimension and np.allclose(
        points[:, ambient_dimension - 1], 0.0
    ):
        ambient_dimension -= 1
    points = points[:, :ambient_dimension]

    corner_ids = sorted(
        {
            int(value)
            for _source_index, cell_block in volume_blocks
            for value in np.asarray(cell_block.data)[
                :, : MESHIO_CELL_TYPES[cell_block.cell_type][2]
            ].reshape((-1,))
        }
    )
    compact = {value: index for index, value in enumerate(corner_ids)}
    mesh_coordinates = points[corner_ids]
    blocks = []
    coordinate_elements = {}
    coordinate_routes = {}
    volume_routes: dict[int, np.ndarray] = {}
    next_cell_id = 0
    for block_index, (source_index, cell_block) in enumerate(volume_blocks):
        cell_kind, order, corner_count = MESHIO_CELL_TYPES[cell_block.cell_type]
        name = f"{cell_kind}_{block_index}"
        data = np.asarray(cell_block.data, dtype=np.int32)
        corners = np.asarray(
            [[compact[int(value)] for value in row[:corner_count]] for row in data],
            dtype=np.int32,
        )
        global_ids = np.arange(next_cell_id, next_cell_id + data.shape[0], dtype=np.int64)
        volume_routes[source_index] = global_ids
        next_cell_id += data.shape[0]
        blocks.append(
            CellBlock(
                name,
                cell_kind,
                corners,
                global_ids=global_ids,
            )
        )
        element = lagrange_element(cell_kind, order)
        permutation = _geometry_permutation(cell_block.cell_type, cell_kind, order)
        coordinate_elements[name] = element
        coordinate_routes[name] = data[:, permutation]
    mesh = CellMesh(mesh_coordinates, tuple(blocks))
    coordinate_spec = CellGeometrySpec(
        coordinate_elements,
        coordinate_routes,
        points,
    )

    normalized_volumes, normalized_boundaries, selected_source_facets = (
        _route_imported_cell_sets(
            mesh, topological_dimension, source, volume_routes, compact
        )
    )

    source_volume_count = sum(
        np.asarray(block.data).shape[0] for _index, block in volume_blocks
    )
    source_facet_count = 0
    for cell_block in source.cells:
        is_facet = (
            topological_dimension == 2 and cell_block.cell_type in ("line", "line3")
        ) or (
            topological_dimension == 3
            and cell_block.cell_type in ("triangle", "triangle6", "quad", "quad9")
        )
        if is_facet:
            source_facet_count += np.asarray(cell_block.data).shape[0]
    source_cell_count = sum(np.asarray(block.data).shape[0] for block in source.cells)
    imported_facet_count = len(selected_source_facets)
    other_cell_count = source_cell_count - source_volume_count - source_facet_count
    dropped_facet_count = source_facet_count - imported_facet_count
    losses = []
    if dropped_facet_count:
        losses.append(f"dropped_ungrouped_facet_cells:{dropped_facet_count}")
    if other_cell_count:
        losses.append(f"dropped_unsupported_cells:{other_cell_count}")
    if ambient_dimension != np.asarray(source.points).shape[1]:
        losses.append(
            f"dropped_zero_coordinate_axes:{np.asarray(source.points).shape[1] - ambient_dimension}"
        )
    for name, values in (
        ("point_data", tuple(sorted(str(value) for value in source.point_data))),
        ("cell_data", tuple(sorted(str(value) for value in source.cell_data))),
        ("point_sets", tuple(sorted(str(value) for value in source.point_sets))),
    ):
        if values:
            losses.append(f"{name}_not_imported:{','.join(values)}")
    if source.periodic:
        losses.append(f"gmsh_periodic_not_imported:{len(source.periodic)}")
    metadata = {
        "field_data": source.field_data,
        "info": source.info,
        "gmsh_periodic": source.periodic,
        "cell_set_names": tuple(sorted(str(value) for value in source.cell_sets)),
        "point_set_names": tuple(sorted(str(value) for value in source.point_sets)),
        "point_data_names": tuple(sorted(str(value) for value in source.point_data)),
        "cell_data_names": tuple(sorted(str(value) for value in source.cell_data)),
    }
    metadata["source_content_id"] = source_id
    source_counts = {
        "points": points.shape[0],
        "volume_cells": source_volume_count,
        "facet_cells": source_facet_count,
        "other_cells": other_cell_count,
    }
    imported_counts = {
        "points": points.shape[0],
        "volume_cells": source_volume_count,
        "facet_cells": imported_facet_count,
        "other_cells": 0,
    }
    dropped_counts = {
        "points": 0,
        "volume_cells": 0,
        "facet_cells": dropped_facet_count,
        "other_cells": other_cell_count,
    }
    report = FiniteElementMeshImportReport(
        tuple(block.name for block in blocks),
        tuple(block.cell_kind for block in blocks),
        tuple(MESHIO_CELL_TYPES[block.cell_type][1] for _index, block in volume_blocks),
        tuple(normalized_boundaries),
        points.shape[0],
        volume_names=tuple(normalized_volumes),
        source_path=str(source_path),
        source_format=profile.profile_id,
        source_metadata=metadata,
        losses=losses,
        source_entity_counts=source_counts,
        imported_entity_counts=imported_counts,
        dropped_entity_counts=dropped_counts,
    )
    return FiniteElementMeshImport(
        mesh,
        coordinate_spec,
        normalized_boundaries,
        report,
        volume_groups=normalized_volumes,
    )


def read_exodus_high_order_arrays(
    coordinates: ArrayLike, connectivity: ArrayLike, cell_kind: str, /
) -> CellMesh:
    return CellMesh(
        jnp.asarray(coordinates),
        (
            CellBlock(
                "exodus", str(cell_kind), jnp.asarray(connectivity, dtype=jnp.int32)
            ),
        ),
    )


__all__ = [
    "FiniteElementMeshImport",
    "FiniteElementMeshImportReport",
    "FusedMortarAction",
    "FusedTensorTransfer",
    "HPMixedPrecisionPolicy",
    "HPWorksetMemoryPlan",
    "PersistentSemanticCache",
    "read_exodus_high_order_arrays",
    "read_finite_element_mesh",
    "write_adaptive_vtk",
    "write_adaptive_xdmf",
    "write_hp_forest",
]
