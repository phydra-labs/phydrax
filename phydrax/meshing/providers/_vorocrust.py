#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
from __future__ import annotations

import hashlib
import os
import select
import shutil
import signal
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..._external_runtime import NativeWorkerIdentity, NativeWorkerPolicy
from ..._host_io import open_regular_file
from ..._identity import SemanticProvenance
from ...discretization import CellMesh
from ...geometry.surface import SurfaceModel
from ...logging import emit
from .._canonical import certify_cell_mesh
from .._contracts import (
    MeshingCapability,
    MeshingDerivativeMode,
    MeshingExecutionMode,
    MeshingFailure,
    MeshingFailureCategory,
    MeshingOperation,
    MeshingProviderInfo,
    MeshingSourceKind,
)
from .._result import CellMeshingResult, MeshingComplianceReport, MeshingRuntimeInfo
from .._trace import (
    MeshingStageKind,
    MeshingStageReport,
    MeshingStageStatus,
    MeshingTrace,
)
from ._worker import ProviderWorker


_SEED_HEADER = b"x1coord, x2coord, x3coord, radius"
_DIGESTS = ("source_sha256", "config_sha256", "library_sha256")
# Hard ceilings enforced by native/providers/vorocrust/worker.cpp.
_HARD_MAX_VERTICES = 10_000_000
_HARD_MAX_FACES = 50_000_000
_HARD_MAX_CONNECTIVITY = 500_000_000
_OUTPUT_ARRAYS = frozenset(
    (
        "vertices",
        "face_offsets",
        "face_vertices",
        "face_seeds",
        "seed_points",
        "seed_regions",
    )
)


@dataclass(frozen=True)
class VoroCrustOptions:
    """VoroCrust sampling controls and extraction acceptance tolerances.

    The relative-volume tolerance bounds source-volume error after assembling
    provider-indexed polyhedral output. Vertex identity follows the IDs in the
    packed VoroCrust connectivity; coordinate proximity never merges vertices.
    Upstream VoroCrust exposes no bounded native output preallocator; setting
    ``require_native_output_preallocation=True`` fails closed with
    ``UNSUPPORTED_CAPABILITY`` rather than claiming preallocation enforcement.
    """

    maximum_radius: float
    lipschitz_constant: float = 0.25
    feature_angle_degrees: float = 60.0
    relative_volume_tolerance: float = 1e-6
    require_native_output_preallocation: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.maximum_radius) or self.maximum_radius <= 0:
            raise ValueError("maximum_radius must be positive and finite.")
        if (
            not np.isfinite(self.lipschitz_constant)
            or not 0 <= self.lipschitz_constant < 1
        ):
            raise ValueError("lipschitz_constant must lie in [0, 1).")
        if (
            not np.isfinite(self.feature_angle_degrees)
            or not 0 < self.feature_angle_degrees < 180
        ):
            raise ValueError("feature_angle_degrees must lie in (0, 180).")
        if (
            not np.isfinite(self.relative_volume_tolerance)
            or not 0 < self.relative_volume_tolerance < 1
        ):
            raise ValueError("relative_volume_tolerance must lie in (0, 1).")
        if not isinstance(self.require_native_output_preallocation, bool):
            raise TypeError("require_native_output_preallocation must be a bool.")


def _conversion(message: str, /) -> MeshingFailure:
    return MeshingFailure(MeshingFailureCategory.CONVERSION_FAILED, message)


def _executable(value: str | Path) -> str:
    path = shutil.which(str(value))
    if path is None:
        raise MeshingFailure(
            MeshingFailureCategory.PROVIDER_UNAVAILABLE,
            f"Executable is unavailable: {value}",
        )
    return str(Path(path).resolve())


def _file_sha256(path: str | Path, /) -> str:
    with open_regular_file(path) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _extraction_limits(policy: NativeWorkerPolicy, /) -> dict[str, int]:
    """Entity and connectivity limits matching native/providers/vorocrust/worker.cpp."""
    output_bytes = policy.maximum_output_exchange_bytes
    return {
        "maximum_vertices": min(_HARD_MAX_VERTICES, max(1, output_bytes // 24)),
        "maximum_faces": min(_HARD_MAX_FACES, max(1, output_bytes // 24)),
        "maximum_connectivity_entries": min(
            _HARD_MAX_CONNECTIVITY, max(1, output_bytes // 8)
        ),
    }


def _terminate_process(process: subprocess.Popen[bytes], /) -> None:
    if process.poll() is None:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _closed_surface_volume(points: np.ndarray, faces: np.ndarray, /) -> float:
    """Signed volume of a closed triangle mesh, shifted per connected component.

    Translating each closed component to one of its own vertices eliminates
    origin-dependent catastrophic cancellation while preserving exact closed-shell
    volume algebraically.
    """
    rows = np.repeat(np.arange(faces.shape[0], dtype=np.int64), 3)
    graph = coo_matrix(
        (
            np.ones(rows.size, dtype=np.int8),
            (rows, faces.reshape(-1) + faces.shape[0]),
        ),
        shape=(faces.shape[0] + points.shape[0], faces.shape[0] + points.shape[0]),
    )
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[: faces.shape[0]]
    total = 0.0
    for component in np.unique(face_labels):
        component_faces = faces[face_labels == component]
        origin = points[component_faces[0, 0]]
        shifted = points[component_faces] - origin
        total += float(
            np.sum(np.sum(shifted[:, 0] * np.cross(shifted[:, 1], shifted[:, 2]), axis=1))
            / 6.0
        )
    return total


def _run(command: list[str], directory: Path, policy: NativeWorkerPolicy, /) -> None:
    started = monotonic()
    deadline = started + policy.operation_timeout_seconds
    emit(
        "DEBUG",
        "provider.process.started",
        "VoroCrust process started",
        executable=Path(command[0]).name,
        provider="vorocrust",
    )
    try:
        process = subprocess.Popen(
            command,
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
    except OSError as error:
        emit(
            "ERROR",
            "provider.process.failed",
            "VoroCrust process was unavailable",
            elapsed_seconds=monotonic() - started,
            failure_category="provider_unavailable",
            provider="vorocrust",
        )
        raise MeshingFailure(
            MeshingFailureCategory.PROVIDER_UNAVAILABLE,
            "VoroCrust process could not be launched.",
        ) from error
    written = 0
    stdout = process.stdout
    try:
        with (directory / "provider.log").open("wb") as log:
            if stdout is not None and os.name == "posix":
                descriptor = stdout.fileno()
                while True:
                    remaining = deadline - monotonic()
                    if remaining <= 0.0:
                        _terminate_process(process)
                        emit(
                            "ERROR",
                            "provider.process.failed",
                            "VoroCrust process timed out",
                            elapsed_seconds=monotonic() - started,
                            failure_category="timeout",
                            provider="vorocrust",
                        )
                        raise MeshingFailure(
                            MeshingFailureCategory.TIMED_OUT,
                            "VoroCrust sampler exceeded operation_timeout_seconds.",
                            stage="sampling",
                        )
                    ready, _, _ = select.select(
                        [descriptor], [], [], min(remaining, 0.05)
                    )
                    if not ready:
                        continue
                    chunk = os.read(descriptor, 65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > policy.maximum_log_bytes:
                        _terminate_process(process)
                        emit(
                            "ERROR",
                            "provider.process.failed",
                            "VoroCrust sampler log exceeded bound",
                            elapsed_seconds=monotonic() - started,
                            failure_category="resource_exhausted",
                            provider="vorocrust",
                        )
                        raise MeshingFailure(
                            MeshingFailureCategory.RESOURCE_EXHAUSTED,
                            "VoroCrust sampler log exceeded maximum_log_bytes.",
                            stage="sampling",
                        )
                    log.write(chunk)
                remaining = max(0.0, deadline - monotonic())
                try:
                    returncode = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired as error:
                    _terminate_process(process)
                    emit(
                        "ERROR",
                        "provider.process.failed",
                        "VoroCrust process timed out",
                        elapsed_seconds=monotonic() - started,
                        failure_category="timeout",
                        provider="vorocrust",
                    )
                    raise MeshingFailure(
                        MeshingFailureCategory.TIMED_OUT,
                        "VoroCrust sampler exceeded operation_timeout_seconds.",
                        stage="sampling",
                    ) from error
            else:
                try:
                    output, _ = process.communicate(
                        timeout=policy.operation_timeout_seconds
                    )
                except subprocess.TimeoutExpired as error:
                    _terminate_process(process)
                    raise MeshingFailure(
                        MeshingFailureCategory.TIMED_OUT,
                        "VoroCrust sampler exceeded operation_timeout_seconds.",
                        stage="sampling",
                    ) from error
                if output is not None:
                    if len(output) > policy.maximum_log_bytes:
                        raise MeshingFailure(
                            MeshingFailureCategory.RESOURCE_EXHAUSTED,
                            "VoroCrust sampler log exceeded maximum_log_bytes.",
                            stage="sampling",
                        )
                    log.write(output)
                returncode = process.returncode
    finally:
        if stdout is not None:
            stdout.close()
        if process.poll() is None:
            _terminate_process(process)
    if returncode:
        emit(
            "ERROR",
            "provider.process.failed",
            "VoroCrust process failed",
            elapsed_seconds=monotonic() - started,
            failure_category="nonzero_exit",
            provider="vorocrust",
            return_code=returncode,
        )
        raise MeshingFailure(
            MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
            f"VoroCrust process exited with code {returncode}.",
        )
    emit(
        "DEBUG",
        "provider.process.completed",
        "VoroCrust process completed",
        elapsed_seconds=monotonic() - started,
        provider="vorocrust",
        return_code=returncode,
    )


def _provider_info(
    identity: NativeWorkerIdentity, /
) -> tuple[MeshingProviderInfo, dict[str, str]]:
    """Provider identity from the worker's hello record, probed once per session."""
    reported = identity.reported
    revision = reported.get("revision")
    digests = {name: reported.get(name) for name in _DIGESTS}
    if (
        reported.get("provider") != "vorocrust"
        or not isinstance(revision, str)
        or not revision
        or any(character.isspace() for character in revision)
        or not isinstance(reported.get("operations"), list)
        or "extract" not in reported["operations"]
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in digests.values()
        )
    ):
        raise MeshingFailure(
            MeshingFailureCategory.PROVIDER_UNAVAILABLE,
            "Unsupported phydrax-vorocrust-worker identity; it must report the exact "
            "revision and source/configuration/library SHA-256 identities.",
            stage="startup",
        )
    # ty: ignore[invalid-return-type]
    return (
        MeshingProviderInfo(
            "vorocrust",
            revision,
            "BSD-3-Clause",
            operations=(MeshingOperation.MESH_VOLUME,),
            source_kinds=(MeshingSourceKind.SURFACE,),
            capabilities=(MeshingCapability.POLYHEDRAL,),
            cell_kinds=("polyhedron",),
            dimensions=(3,),
            execution_modes=(MeshingExecutionMode.SUBPROCESS,),
        ),
        {"revision": revision, **digests},
    )


def _read_seeds(
    path: Path, /, *, maximum_bytes: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse vc_mesh seeds.csv into coordinates, sizing radii, and region IDs."""
    if maximum_bytes is not None and path.stat().st_size > maximum_bytes:
        raise MeshingFailure(
            MeshingFailureCategory.RESOURCE_EXHAUSTED,
            "VoroCrust seeds.csv exceeds the configured input exchange byte bound.",
            stage="sampling",
        )
    with path.open("rb") as stream:
        header = stream.readline().rstrip(b"\r\n")
        if header != _SEED_HEADER:
            raise _conversion("Unexpected VoroCrust seed CSV header.")
        try:
            table = np.loadtxt(
                stream, delimiter=",", dtype=np.float64, ndmin=2, encoding=None
            )
        except ValueError as error:
            raise _conversion(f"Invalid VoroCrust seed rows: {error}") from error
    if table.shape[0] == 0:
        raise _conversion("VoroCrust produced no seeds.")
    if table.shape[1] != 5:
        raise _conversion("VoroCrust seed rows require five columns.")
    points, radii, regions = table[:, :3], table[:, 3], table[:, 4]
    if (
        not np.all(np.isfinite(table))
        or np.any(radii <= 0)
        or np.any(regions != np.floor(regions))
        or np.any((regions < 0) | (regions > table.shape[0]))
    ):
        raise _conversion("VoroCrust seeds require finite points, radii, and regions.")
    return (
        np.ascontiguousarray(points),
        np.ascontiguousarray(radii),
        regions.astype(np.int64),
    )


def _extraction_arrays(arrays: Mapping[str, np.ndarray], /) -> tuple[np.ndarray, ...]:
    """Validate the extraction worker's packed output before any assembly."""
    if set(arrays) != _OUTPUT_ARRAYS:
        raise _conversion("VoroCrust extraction output arrays are incomplete.")
    points = np.asarray(arrays["vertices"], dtype=np.float64)
    offsets = np.asarray(arrays["face_offsets"], dtype=np.int64)
    loops = np.asarray(arrays["face_vertices"], dtype=np.int64)
    pairs = np.asarray(arrays["face_seeds"], dtype=np.int64)
    seeds = np.asarray(arrays["seed_points"], dtype=np.float64)
    regions = np.asarray(arrays["seed_regions"], dtype=np.int64)
    vertex_count, face_count, seed_count = points.shape[0], pairs.shape[0], seeds.shape[0]
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or vertex_count == 0
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or face_count == 0
        or offsets.shape != (face_count + 1,)
        or seeds.ndim != 2
        or seeds.shape[1] != 3
        or regions.shape != (seed_count,)
        or not np.all(np.isfinite(points))
        or not np.all(np.isfinite(seeds))
        or np.any(regions < 0)
    ):
        raise _conversion("Invalid VoroCrust point or seed arrays.")
    if (
        offsets[0] != 0
        or offsets[-1] != loops.size
        or np.any(np.diff(offsets) < 3)
        or np.any((loops < 0) | (loops >= vertex_count))
        or np.any((pairs < 0) | (pairs >= seed_count))
    ):
        raise _conversion("VoroCrust connectivity index is out of bounds.")
    return points, offsets, loops, pairs, seeds, regions


def _polyhedra(
    arrays: Mapping[str, np.ndarray],
    /,
) -> tuple[CellMesh, int]:
    """Assemble polyhedra using VoroCrust's provider-declared vertex identity.

    Face loops retain their packed vertex indices; consecutive repeated indices
    are removed and faces left with fewer than three vertices are counted as
    collapsed. Every face bounds each of its interior seeds, oriented away from
    that seed. Separate vertex IDs are never merged by coordinate proximity, so
    cell connectivity that is not closed as supplied is refused.

    Returns the mesh and the collapsed face count.
    """
    points, offsets, loops, pairs, seeds, regions = _extraction_arrays(arrays)
    interior = np.flatnonzero(regions > 0)
    if interior.size == 0:
        raise _conversion("VoroCrust produced no interior cells.")
    widths = np.diff(offsets)
    entry_faces = np.repeat(np.arange(widths.size), widths)
    previous = np.arange(loops.size) - 1
    previous[offsets[:-1]] = offsets[1:] - 1
    keep = loops != loops[previous]
    kept = np.bincount(entry_faces[keep], minlength=widths.size)
    retained = kept >= 3
    collapsed_faces = np.count_nonzero(~retained)
    keep &= retained[entry_faces]
    if not np.any(retained):
        raise _conversion("VoroCrust interior cells must be bounded by faces.")
    faces, sizes = np.flatnonzero(retained), kept[retained]
    values, loop_faces = loops[keep], np.repeat(np.arange(faces.size), sizes)
    starts = np.concatenate(([0], np.cumsum(sizes)))
    following = np.arange(values.size) + 1
    following[starts[1:] - 1] = starts[:-1]
    corners = points[values]
    anchors = corners[starts[:-1]][loop_faces]
    areas = np.add.reduceat(
        np.cross(corners - anchors, corners[following] - anchors), starts[:-1], axis=0
    )
    centroids = np.add.reduceat(corners, starts[:-1], axis=0) / sizes[:, None]
    # One incidence per (face, interior side seed), ordered by cell then face.
    sides = pairs[faces]
    incident = regions[sides] > 0
    incidence_faces = np.broadcast_to(np.arange(faces.size)[:, None], sides.shape)[
        incident
    ]
    incidence_cells = sides[incident]
    order = np.lexsort((np.nonzero(incident)[1], incidence_faces, incidence_cells))
    incidence_faces, incidence_cells = incidence_faces[order], incidence_cells[order]
    outward = (
        np.sum(
            areas[incidence_faces]
            * (centroids[incidence_faces] - seeds[incidence_cells]),
            axis=1,
        )
        > 0
    )
    cell_faces = np.searchsorted(
        incidence_cells, interior, side="right"
    ) - np.searchsorted(incidence_cells, interior, side="left")
    if np.any(cell_faces == 0):
        raise _conversion("VoroCrust interior cells must be bounded by faces.")
    lengths = sizes[incidence_faces]
    incidence_starts = np.concatenate(([0], np.cumsum(lengths)))
    local = np.arange(incidence_starts[-1]) - np.repeat(incidence_starts[:-1], lengths)
    local = np.where(
        np.repeat(outward, lengths), local, np.repeat(lengths, lengths) - 1 - local
    )
    entries = values[np.repeat(starts[:-1][incidence_faces], lengths) + local]
    used = np.unique(entries)
    mapping = np.full(points.shape[0], -1, dtype=np.int64)
    mapping[used] = np.arange(used.size)
    # CellMesh.from_polyhedra consumes nested face sequences; splitting the
    # packed loops is its input boundary. Backend cells that do not close into
    # oriented polytopes (for example corners VoroCrust left unwelded) are a
    # conversion failure of the provider output, not an invalid caller input.
    face_loops = np.split(mapping[entries], incidence_starts[1:-1])
    cell_starts = np.concatenate(([0], np.cumsum(cell_faces)))
    try:
        mesh = CellMesh.from_polyhedra(
            points[used],
            tuple(
                tuple(face_loops[start:stop])
                for start, stop in zip(cell_starts[:-1], cell_starts[1:], strict=True)
            ),
            vertex_global_ids=used,
            cell_global_ids=interior,
        )
    except ValueError as error:
        raise _conversion(f"VoroCrust cells are not closed polytopes: {error}") from error
    # ty: ignore[invalid-return-type]
    return mesh, collapsed_faces


class VoroCrustProvider:
    """Real VoroCrust sampling and public-API packed polyhedron extraction.

    ``executable`` is the upstream ``vc_mesh`` CLI, run once per call as a
    ``phydrax-vorocrust-worker`` session (explicit ``worker`` path, else native
    ``ProviderConfig.workers`` or PHYDRAX_VOROCRUST_WORKER, else PATH), launched
    lazily with identity probed once.
    Radius is the backend sphere-sizing bound, not a guaranteed cell-edge size.
    Material/selection transfer is not inferred from provisional seed colors.
    """

    def __init__(
        self,
        executable: str | Path = "vc_mesh",
        worker: str | os.PathLike[str] | None = None,
        *,
        policy: NativeWorkerPolicy | None = None,
    ) -> None:
        self.executable = _executable(executable)
        self.worker = ProviderWorker(
            "vorocrust",
            executable=worker,
            setting="vorocrust",
            default_executable="phydrax-vorocrust-worker",
            build_hint=(
                "Build native/providers/vorocrust and set PHYDRAX_VOROCRUST_WORKER "
                "or pass worker."
            ),
            policy=policy,
        )

    def info(self) -> MeshingProviderInfo:
        return _provider_info(self.worker.identity)[0]

    def close(self) -> None:
        self.worker.close()

    def __enter__(self) -> VoroCrustProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def execute(
        self,
        surface: SurfaceModel,
        options: VoroCrustOptions,
        /,
    ) -> CellMeshingResult:
        if not isinstance(surface, SurfaceModel) or not isinstance(
            options, VoroCrustOptions
        ):
            raise TypeError("Expected SurfaceModel and VoroCrustOptions.")
        if options.require_native_output_preallocation:
            raise MeshingFailure(
                MeshingFailureCategory.UNSUPPORTED_CAPABILITY,
                "Upstream VoroCrust exposes no bounded native output preallocator; "
                "only pre-call Euler bounds and exchange byte limits are enforced.",
            )
        if surface.selections or surface.interfaces or surface.metadata.cell_tags:
            raise MeshingFailure(
                MeshingFailureCategory.UNSUPPORTED_CAPABILITY,
                "VoroCrust does not transfer source selections, interfaces, or material tags.",
            )
        faces = np.concatenate(
            [np.asarray(block.vertices) for block in surface.mesh.blocks]
        )
        points = np.asarray(surface.mesh.coordinates, dtype=np.float64)
        edges = np.sort(
            np.concatenate((faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)])), axis=1
        )
        _, counts = np.unique(edges, axis=0, return_counts=True)
        if np.any(counts != 2):
            raise MeshingFailure(
                MeshingFailureCategory.INVALID_SOURCE,
                "VoroCrust requires a closed manifold surface.",
            )
        source_volume = _closed_surface_volume(points, faces)
        if not np.isfinite(source_volume) or source_volume <= 0:
            raise MeshingFailure(
                MeshingFailureCategory.INVALID_SOURCE,
                "VoroCrust requires outward-oriented positive-volume input.",
            )
        _provider_info(self.worker.identity)
        sampler_executable_sha256 = _file_sha256(self.executable)
        with TemporaryDirectory(prefix="phydrax-vorocrust-") as temporary:
            directory = Path(temporary)
            with (directory / "surface.obj").open("w") as stream:
                np.savetxt(stream, points, fmt="v %.17g %.17g %.17g")
                np.savetxt(stream, faces.astype(np.int64) + 1, fmt="f %d %d %d")
            (directory / "vc.in").write_text(
                f"INPUT_MESH_FILE = surface.obj\nR_MAX = {options.maximum_radius:.17g}\n"
                f"LIP_CONST = {options.lipschitz_constant:.17g}\n"
                f"VC_ANGLE = {options.feature_angle_degrees:.17g}\nNUM_THREADS = 1\n"
            )
            _run([self.executable, "-vc", "vc.in"], directory, self.worker.policy)
            seeds = directory / "seeds.csv"
            if not seeds.is_file():
                raise MeshingFailure(
                    MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                    "VoroCrust produced no seeds.",
                )
            sampler_seeds_sha256 = _file_sha256(seeds)
            seed_points, seed_radii, seed_regions = _read_seeds(
                seeds, maximum_bytes=self.worker.policy.maximum_input_exchange_bytes
            )
        with self.worker._lock:
            identity = self.worker.session().identity
            provider, extractor_identity = _provider_info(identity)
            call = self.worker.call(
                "extract",
                _extraction_limits(self.worker.policy),
                {
                    "seeds": seed_points,
                    "seed_radii": seed_radii,
                    "seed_regions": seed_regions,
                },
            )
        if call.evidence.get("session_id") != identity.session_id:
            raise _conversion(
                "VoroCrust call evidence does not match its executing session."
            )
        mesh, collapsed_faces = _polyhedra(call.arrays)
        native = certify_cell_mesh(mesh, surface.metadata.coordinate_contract)
        volume = float(np.sum(np.asarray(native.quality.evaluation.measures)))
        error = abs(volume - source_volume) / source_volume
        if error > options.relative_volume_tolerance:
            raise MeshingFailure(
                MeshingFailureCategory.COMPLIANCE_FAILED,
                "VoroCrust output does not preserve source enclosed volume.",
            )
        provenance = SemanticProvenance(
            {
                "kind": "vorocrust-volume",
                "source": surface.mesh.mesh_id,
                "sampler_executable": Path(self.executable).name,
                "sampler_executable_sha256": sampler_executable_sha256,
                "sampler_seeds_sha256": sampler_seeds_sha256,
                "extractor_identity": tuple(
                    extractor_identity[name] for name in _DIGESTS
                ),
                "exchange_size_limits_enforced": True,
                "native_output_preallocation_enforced": False,
                "options": (
                    options.maximum_radius,
                    options.lipschitz_constant,
                    options.feature_angle_degrees,
                    options.relative_volume_tolerance,
                    options.require_native_output_preallocation,
                ),
                "input_manifest_sha256": call.evidence["input_manifest_sha256"],
                "output_manifest_sha256": call.evidence["output_manifest_sha256"],
                "worker_sequence": call.sequence,
                "worker_peak_rss_bytes": call.evidence["peak_rss_bytes"],
            },
            resource_ids={
                "worker_identity": identity.identity_id,
                "worker_session": identity.session_id,
            },
        )
        compliance = MeshingComplianceReport(
            provenance.semantic_id,
            achieved=(
                ("relative_volume_error", error),
                ("collapsed_zero_area_faces", float(collapsed_faces)),
            ),
        )
        trace = MeshingTrace(
            (
                MeshingStageReport(
                    MeshingStageKind.VOLUME_FILL,
                    MeshingStageStatus.PASSED,
                    input_ids=(surface.mesh.mesh_id,),
                    output_ids=(native.mesh.mesh_id,),
                ),
                *native.trace.stages,
            )
        )
        return CellMeshingResult(
            native.mesh,
            native.geometry,
            native.coordinate_contract,
            native.audit,
            native.quality,
            compliance,
            trace,
            provider,
            MeshingRuntimeInfo(
                provider.provider_id,
                provider.version,
                MeshingExecutionMode.SUBPROCESS,
                deterministic=False,
            ),
            MeshingDerivativeMode.NONDIFFERENTIABLE,
            provenance,
        )


__all__ = ["VoroCrustProvider", "VoroCrustOptions"]
