#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""ISO 10303-21 AP242 tessellated B-Rep reader and writer."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, final

import equinox as eqx
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._publication import PublicationMode, publish_bytes
from .._strict import StrictModule
from ..geometry.surface._contracts import SurfaceAuditPolicy, SurfaceMetadata
from ..geometry.surface._model import _surface_connectivity, SurfaceModel
from ..typing import checked, parse
from ..units._dimension import LENGTH
from ..units._unit import conversion_factor, UnitDefinition
from ._cad_io import (
    _read_confined_resource,
    CadResource,
    compress_step_payload,
    decompress_step_payload,
)
from ._cad_policy import (
    CadImportPolicy,
    CadInterchangeError,
    refuse,
    si_prefix_for,
)
from ._report import AdapterFormatProfile, AdapterReport, AdapterStatus
from ._step_brep import _Decoder, _presentation_colors
from ._step_codec import (
    _Instance,
    _instances_named,
    _parse_step_native,
    _Ref,
    _schema,
    StepSchema,
)
from ._step_writer import _real, _refs, _SCHEMA_IDENTIFIERS, _string


_TESSELLATED_REPRESENTATIONS = frozenset(
    {
        "TESSELLATED_SHAPE_REPRESENTATION",
        "SHAPE_REPRESENTATION",
    }
)
_TESSELLATED_ITEMS = frozenset(
    {
        "TESSELLATED_SOLID",
        "TESSELLATED_SHELL",
        "TRIANGULATED_FACE",
        "COMPLEX_TRIANGULATED_FACE",
    }
)
_KNOWN_LENGTH_SYMBOLS: dict[Fraction, str] = {
    Fraction(1): "m",
    Fraction(1, 1000): "mm",
    Fraction(1, 100): "cm",
    Fraction(1, 1_000_000): "um",
    Fraction(1000): "km",
    Fraction(254, 10_000): "in",
    Fraction(3048, 10_000): "ft",
}


def _length_unit_symbol(length_meters: Fraction, /) -> str:
    return _KNOWN_LENGTH_SYMBOLS.get(length_meters, f"{float(length_meters):.17g} m")


@final
class StepTessellatedFaceGroup(StrictModule):
    """One AP242 tessellated face group mapped to a contiguous triangle range."""

    face_index: int = eqx.field(static=True)
    name: str = eqx.field(static=True)
    triangle_range: tuple[int, int] = eqx.field(static=True)
    color_rgb: tuple[float, float, float] | None = eqx.field(static=True)

    def __init__(
        self,
        face_index: int,
        name: str,
        triangle_range: tuple[int, int],
        color_rgb: tuple[float, float, float] | None = None,
    ) -> None:
        if (
            isinstance(face_index, (bool, np.bool_))
            or not isinstance(face_index, int)
            or face_index < 0
        ):
            raise ValueError(
                f"StepTessellatedFaceGroup.face_index must be a nonnegative int; got {face_index!r}"
            )
        if not isinstance(name, str):
            raise TypeError(
                f"StepTessellatedFaceGroup.name must be str; got {type(name).__name__}"
            )
        if (
            not isinstance(triangle_range, tuple)
            or len(triangle_range) != 2
            or any(
                isinstance(v, (bool, np.bool_)) or not isinstance(v, int) or v < 0
                for v in triangle_range
            )
            or triangle_range[0] > triangle_range[1]
        ):
            raise ValueError(
                f"StepTessellatedFaceGroup.triangle_range must be (start, end) with 0 <= start <= end; got {triangle_range!r}"
            )
        resolved_color: tuple[float, float, float] | None = None
        if color_rgb is not None:
            if (
                not isinstance(color_rgb, tuple)
                or len(color_rgb) != 3
                or any(
                    isinstance(c, (bool, np.bool_))
                    or not isinstance(c, (int, float))
                    or not np.isfinite(c)
                    or not 0.0 <= float(c) <= 1.0
                    for c in color_rgb
                )
            ):
                raise ValueError(
                    f"StepTessellatedFaceGroup.color_rgb must be finite RGB in [0, 1] or None; got {color_rgb!r}"
                )
            resolved_color = (
                float(color_rgb[0]),
                float(color_rgb[1]),
                float(color_rgb[2]),
            )
        self.face_index = face_index
        self.name = name
        self.triangle_range = triangle_range
        self.color_rgb = resolved_color


@final
class StepTessellatedImportResult(StrictModule):
    """Imported AP242 tessellated surface with per-face groups and report."""

    surface: SurfaceModel
    face_groups: tuple[StepTessellatedFaceGroup, ...] = eqx.field(static=True)
    schema: StepSchema = eqx.field(static=True)
    unit_symbol: str = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    provenance: tuple[str, ...] = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        surface: SurfaceModel,
        face_groups: tuple[StepTessellatedFaceGroup, ...],
        schema: StepSchema,
        unit_symbol: str,
        source_id: str,
        provenance: tuple[str, ...],
        report: AdapterReport,
    ) -> None:
        schema_ = parse(schema, StepSchema, "schema")
        if not isinstance(face_groups, tuple) or any(
            not isinstance(g, StepTessellatedFaceGroup) for g in face_groups
        ):
            raise TypeError(
                "StepTessellatedImportResult.face_groups must be a tuple of StepTessellatedFaceGroup."
            )
        if not isinstance(unit_symbol, str) or not unit_symbol:
            raise ValueError("StepTessellatedImportResult.unit_symbol must be nonempty.")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("StepTessellatedImportResult.source_id must be nonempty.")
        if not isinstance(provenance, tuple) or any(
            not isinstance(p, str) for p in provenance
        ):
            raise TypeError(
                "StepTessellatedImportResult.provenance must be a tuple of strings."
            )
        if not report.valid:
            raise ValueError("StepTessellatedImportResult.report must be valid.")
        self.surface = surface
        self.face_groups = face_groups
        self.schema = schema_
        self.unit_symbol = unit_symbol
        self.source_id = source_id
        self.provenance = provenance
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "step-tessellated-import-result",
                "surface": surface.model_id,
                "face_groups": [
                    (g.face_index, g.name, g.triangle_range, g.color_rgb)
                    for g in face_groups
                ],
                "schema": schema_,
                "unit_symbol": unit_symbol,
                "source_id": source_id,
                "report": report.report_id,
            }
        )


@final
class StepTessellatedExportResult(StrictModule):
    """Completed AP242 tessellated STEP export artifact and report."""

    path: Path = eqx.field(static=True)
    schema: StepSchema = eqx.field(static=True)
    triangle_count: int = eqx.field(static=True)
    vertex_count: int = eqx.field(static=True)
    compressed: bool = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        path: Path,
        schema: StepSchema,
        triangle_count: int,
        vertex_count: int,
        compressed: bool,
        report: AdapterReport,
    ) -> None:
        schema_ = parse(schema, StepSchema, "schema")
        for label, count in (
            ("triangle_count", triangle_count),
            ("vertex_count", vertex_count),
        ):
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, int)
                or count < 0
            ):
                raise ValueError(
                    f"StepTessellatedExportResult.{label} must be nonnegative int."
                )
        if not isinstance(compressed, bool):
            raise TypeError("StepTessellatedExportResult.compressed must be bool.")
        if not report.valid:
            raise ValueError("StepTessellatedExportResult.report must be valid.")
        self.path = path
        self.schema = schema_
        self.triangle_count = triangle_count
        self.vertex_count = vertex_count
        self.compressed = compressed
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "step-tessellated-export-result",
                "schema": schema_,
                "triangle_count": triangle_count,
                "vertex_count": vertex_count,
                "compressed": compressed,
                "report": report.report_id,
            }
        )


def _decode_coordinates_list(
    decoder: _Decoder,
    reference: Any,
    /,
    *,
    bulk_coords: dict[int, np.ndarray] | None = None,
) -> tuple[int, np.ndarray]:
    instance = decoder._get(reference)
    record = decoder._simple(instance)
    if record.name == "COORDINATES_LIST":
        _, npoints_, coords_ = decoder._params(instance, 3)
        npoints = decoder._int(npoints_, instance)
        raw_points = decoder._list(coords_, instance)
        if npoints < 0 or len(raw_points) != npoints:
            raise decoder._refuse(
                "malformed",
                instance,
                f"COORDINATES_LIST declares {npoints} points but supplies {len(raw_points)}.",
            )
    elif record.name == "CARTESIAN_POINT_LIST_3D":
        _, coords_ = decoder._params(instance, 2)
        raw_points = decoder._list(coords_, instance)
    else:
        raise decoder._refuse(
            "unsupported-entity",
            instance,
            f"Expected COORDINATES_LIST or CARTESIAN_POINT_LIST_3D; got {record.name}.",
        )
    if bulk_coords is not None and instance.id in bulk_coords:
        fast = bulk_coords[instance.id]
        if fast.shape == (len(raw_points), 3) and bool(np.all(np.isfinite(fast))):
            return instance.id, fast
    points = np.empty((len(raw_points), 3), dtype=np.float64)
    for row_idx, item in enumerate(raw_points):
        coords = decoder._floats(item, instance)
        if coords.shape != (3,):
            raise decoder._refuse(
                "malformed",
                instance,
                "Each tessellated coordinate entry must contain exactly 3 finite reals.",
            )
        points[row_idx] = coords
    return instance.id, points


def _parse_pnindex(
    decoder: _Decoder,
    raw_pnindex: Any,
    coord_count: int,
    instance: _Instance,
    /,
    *,
    bulk_pnindex: dict[int, np.ndarray] | None = None,
) -> np.ndarray | None:
    if raw_pnindex is None:
        return None
    if bulk_pnindex is not None and instance.id in bulk_pnindex:
        raw_arr = bulk_pnindex[instance.id]
        if raw_arr.size == 0:
            return None
        bad = np.flatnonzero((raw_arr < 1) | (raw_arr > coord_count))
        if bad.size > 0:
            bad_val = int(raw_arr[bad[0]])
            raise decoder._refuse(
                "malformed",
                instance,
                f"pnindex entry {bad_val} is out of bounds for {coord_count} coordinates.",
            )
        return raw_arr - 1
    items = decoder._list(raw_pnindex, instance)
    if not items:
        return None
    indices = np.empty((len(items),), dtype=np.int64)
    for pos, value in enumerate(items):
        idx = decoder._int(value, instance)
        if idx < 1 or idx > coord_count:
            raise decoder._refuse(
                "malformed",
                instance,
                f"pnindex entry {idx} is out of bounds for {coord_count} coordinates.",
            )
        indices[pos] = idx - 1
    return indices


def _map_step_index(
    raw_idx: int,
    pnindex: np.ndarray | None,
    coord_count: int,
    instance: _Instance,
    decoder: _Decoder,
    /,
) -> int:
    if pnindex is not None:
        if raw_idx < 1 or raw_idx > pnindex.shape[0]:
            raise decoder._refuse(
                "malformed",
                instance,
                f"Tessellated vertex index {raw_idx} is out of bounds for pnindex length {pnindex.shape[0]}.",
            )
        return int(pnindex[raw_idx - 1])
    if raw_idx < 1 or raw_idx > coord_count:
        raise decoder._refuse(
            "malformed",
            instance,
            f"Tessellated vertex index {raw_idx} is out of bounds for {coord_count} coordinates.",
        )
    return raw_idx - 1


def _decode_triangulated_face(
    decoder: _Decoder,
    instance: _Instance,
    coord_cache: dict[int, tuple[int, int]],
    all_points: list[np.ndarray],
    vertex_offset: int,
    scale: float,
    /,
    *,
    bulk_coords: dict[int, np.ndarray] | None = None,
    bulk_pnindex: dict[int, np.ndarray] | None = None,
    bulk_triangles: dict[int, np.ndarray] | None = None,
) -> tuple[str, np.ndarray, int]:
    record = decoder._simple(instance)
    if record.name == "TRIANGULATED_FACE":
        name_, coords_ref, _, _, _, pnindex_, triangles_ = decoder._params(instance, 7)
        coord_id, coord_pts = _decode_coordinates_list(
            decoder, coords_ref, bulk_coords=bulk_coords
        )
        if coord_id in coord_cache:
            base_offset, coord_count = coord_cache[coord_id]
        else:
            base_offset = vertex_offset
            coord_count = coord_pts.shape[0]
            coord_cache[coord_id] = (base_offset, coord_count)
            all_points.append(coord_pts * scale if scale != 1.0 else coord_pts)
            vertex_offset += coord_count
        pnindex = _parse_pnindex(
            decoder, pnindex_, coord_count, instance, bulk_pnindex=bulk_pnindex
        )
        if bulk_triangles is not None and instance.id in bulk_triangles:
            raw_tri_arr = bulk_triangles[instance.id]
            flat = raw_tri_arr.reshape((-1,))
            if pnindex is not None:
                limit = pnindex.shape[0]
                bad = np.flatnonzero((flat < 1) | (flat > limit))
                if bad.size > 0:
                    bad_val = int(flat[bad[0]])
                    raise decoder._refuse(
                        "malformed",
                        instance,
                        f"Tessellated vertex index {bad_val} is out of bounds for pnindex length {limit}.",
                    )
                tris = (base_offset + pnindex[raw_tri_arr - 1]).astype(np.int32)
            else:
                bad = np.flatnonzero((flat < 1) | (flat > coord_count))
                if bad.size > 0:
                    bad_val = int(flat[bad[0]])
                    raise decoder._refuse(
                        "malformed",
                        instance,
                        f"Tessellated vertex index {bad_val} is out of bounds for {coord_count} coordinates.",
                    )
                tris = (base_offset + (raw_tri_arr - 1)).astype(np.int32)
            name = name_ if isinstance(name_, str) else ""
            return name, tris, vertex_offset
        raw_tris = decoder._list(triangles_, instance)
        tris = np.empty((len(raw_tris), 3), dtype=np.int32)
        for t_idx, raw_tri in enumerate(raw_tris):
            triple = decoder._list(raw_tri, instance)
            if len(triple) != 3:
                raise decoder._refuse(
                    "malformed",
                    instance,
                    "TRIANGULATED_FACE triangle must have 3 indices.",
                )
            for corner in range(3):
                local = _map_step_index(
                    decoder._int(triple[corner], instance),
                    pnindex,
                    coord_count,
                    instance,
                    decoder,
                )
                tris[t_idx, corner] = base_offset + local
        name = name_ if isinstance(name_, str) else ""
        return name, tris, vertex_offset
    if record.name == "COMPLEX_TRIANGULATED_FACE":
        (
            name_,
            coords_ref,
            _,
            _,
            _,
            pnindex_,
            strips_,
            fans_,
        ) = decoder._params(instance, 8)
        coord_id, coord_pts = _decode_coordinates_list(
            decoder, coords_ref, bulk_coords=bulk_coords
        )
        if coord_id in coord_cache:
            base_offset, coord_count = coord_cache[coord_id]
        else:
            base_offset = vertex_offset
            coord_count = coord_pts.shape[0]
            coord_cache[coord_id] = (base_offset, coord_count)
            all_points.append(coord_pts * scale if scale != 1.0 else coord_pts)
            vertex_offset += coord_count
        pnindex = _parse_pnindex(decoder, pnindex_, coord_count, instance)
        out_tris: list[tuple[int, int, int]] = []
        for raw_strip in decoder._list(strips_, instance):
            strip_ids = [
                base_offset
                + _map_step_index(
                    decoder._int(v, instance), pnindex, coord_count, instance, decoder
                )
                for v in decoder._list(raw_strip, instance)
            ]
            if len(strip_ids) < 3:
                raise decoder._refuse(
                    "malformed",
                    instance,
                    "COMPLEX_TRIANGULATED_FACE triangle strip requires at least 3 vertices.",
                )
            for idx in range(len(strip_ids) - 2):
                a, b, c = strip_ids[idx], strip_ids[idx + 1], strip_ids[idx + 2]
                out_tris.append((a, b, c) if idx % 2 == 0 else (b, a, c))
        for raw_fan in decoder._list(fans_, instance):
            fan_ids = [
                base_offset
                + _map_step_index(
                    decoder._int(v, instance), pnindex, coord_count, instance, decoder
                )
                for v in decoder._list(raw_fan, instance)
            ]
            if len(fan_ids) < 3:
                raise decoder._refuse(
                    "malformed",
                    instance,
                    "COMPLEX_TRIANGULATED_FACE triangle fan requires at least 3 vertices.",
                )
            center = fan_ids[0]
            for idx in range(1, len(fan_ids) - 1):
                out_tris.append((center, fan_ids[idx], fan_ids[idx + 1]))
        tris_arr = (
            np.asarray(out_tris, dtype=np.int32)
            if out_tris
            else np.empty((0, 3), dtype=np.int32)
        )
        name = name_ if isinstance(name_, str) else ""
        return name, tris_arr, vertex_offset
    raise decoder._refuse(
        "unsupported-entity",
        instance,
        f"Unsupported tessellated face entity {record.name}.",
    )


def _extract_tessellated_colors(
    decoder: _Decoder, /
) -> dict[int, tuple[float, float, float]]:
    decoded_styles: dict[int, tuple[tuple[float, float, float], ...] | None] = {}
    colors_by_id: dict[int, tuple[float, float, float]] = {}
    for styled in _instances_named(
        decoder.instances, "STYLED_ITEM", by_type=decoder.by_type
    ):
        params = styled.records[0].params
        if (
            len(params) != 3
            or not isinstance(params[2], _Ref)
            or not isinstance(params[1], tuple)
        ):
            continue
        for style_ref in params[1]:
            found = _presentation_colors(
                decoder, style_ref, "PRESENTATION_STYLE_ASSIGNMENT", decoded_styles
            )
            if found:
                colors_by_id.setdefault(params[2].id, found[0])
                break
    return colors_by_id


def _collect_tessellated_faces(
    decoder: _Decoder,
    rep_instance: _Instance,
    colors_by_id: dict[int, tuple[float, float, float]],
    /,
) -> list[tuple[_Instance, tuple[float, float, float] | None]]:
    record = next(
        rec for rec in rep_instance.records if rec.name in _TESSELLATED_REPRESENTATIONS
    )
    if len(record.params) != 3:
        raise decoder._refuse(
            "malformed",
            rep_instance,
            "A tessellated representation requires 3 parameters.",
        )
    faces: list[tuple[_Instance, tuple[float, float, float] | None]] = []
    for item_ref in decoder._list(record.params[1], rep_instance):
        elem = decoder._get(item_ref)
        if elem.complex:
            continue
        name = elem.records[0].name
        if name == "AXIS2_PLACEMENT_3D":
            continue
        if name in ("TESSELLATED_SOLID", "TESSELLATED_SHELL"):
            params = elem.records[0].params
            if len(params) not in (2, 3):
                raise decoder._refuse(
                    "malformed", elem, f"{name} expects 2 or 3 parameters."
                )
            parent_color = colors_by_id.get(elem.id)
            for child_ref in decoder._list(params[1], elem):
                child = decoder._get(child_ref)
                faces.append((child, colors_by_id.get(child.id, parent_color)))
        elif name in ("TRIANGULATED_FACE", "COMPLEX_TRIANGULATED_FACE"):
            faces.append((elem, colors_by_id.get(elem.id)))
    return faces


def _decode_tessellated_resource(
    resource: CadResource, policy: CadImportPolicy, /
) -> StepTessellatedImportResult:
    payload, compressed = decompress_step_payload(resource.data)
    parsed = _parse_step_native(payload, bulk_tessellated=True)
    schema = _schema(parsed.header)
    decoder = _Decoder(
        parsed.instances,
        policy,
        by_type=parsed.by_type,
        entity_order=parsed.entity_order,
    )
    decoder.children = parsed.children
    rep_instances: list[_Instance] = []
    seen_reps: set[int] = set()
    for rep_kind in ("TESSELLATED_SHAPE_REPRESENTATION", "SHAPE_REPRESENTATION"):
        for inst in parsed.by_type.get(rep_kind, ()):
            if inst.id not in seen_reps:
                seen_reps.add(inst.id)
                rep_instances.append(inst)
    rep_instances.sort(key=lambda inst: parsed.entity_order[inst.id])
    colors_by_id = _extract_tessellated_colors(decoder)
    coord_cache: dict[int, tuple[int, int]] = {}
    all_points: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    face_groups: list[StepTessellatedFaceGroup] = []
    cell_tags: list[str] = []
    vertex_offset = 0
    tri_offset = 0
    unit_symbol: str | None = None
    for rep_inst in rep_instances:
        rep_faces = _collect_tessellated_faces(decoder, rep_inst, colors_by_id)
        if not rep_faces:
            continue
        rep_record = next(
            rec for rec in rep_inst.records if rec.name in _TESSELLATED_REPRESENTATIONS
        )
        rep_units = decoder._context_units(rep_record.params[2])
        if unit_symbol is None:
            unit_symbol = _length_unit_symbol(rep_units.length_meters)
        for face_inst, color_rgb in rep_faces:
            face_name, tris, vertex_offset = _decode_triangulated_face(
                decoder,
                face_inst,
                coord_cache,
                all_points,
                vertex_offset,
                rep_units.scale,
                bulk_coords=parsed.bulk_coordinate_lists,
                bulk_pnindex=parsed.bulk_triangulated_pnindex,
                bulk_triangles=parsed.bulk_triangulated_triangles,
            )
            n_tris = tris.shape[0]
            if n_tris == 0:
                continue
            face_index = len(face_groups)
            resolved_name = face_name if face_name else f"face_{face_index}"
            face_groups.append(
                StepTessellatedFaceGroup(
                    face_index,
                    resolved_name,
                    (tri_offset, tri_offset + n_tris),
                    color_rgb=color_rgb,
                )
            )
            cell_tags.extend([resolved_name] * n_tris)
            all_tris.append(tris)
            tri_offset += n_tris
    if not all_tris or unit_symbol is None:
        raise refuse(
            "unsupported-entity",
            "DATA",
            "The file contains no AP242 tessellated triangles.",
        )
    vertices = np.concatenate(all_points, axis=0)
    triangles = np.concatenate(all_tris, axis=0)
    source_id = resource.source_identity("step-tessellated")
    provenance = (
        f"step-tessellated-schema:{schema}",
        f"source-artifact-sha256:{resource.digest}",
        f"source-length-unit:{unit_symbol}",
        *(("compressed:gzip",) if compressed else ()),
        *((f"source-path:{resource.source_path}",) if resource.source_path else ()),
    )
    metadata = SurfaceMetadata(
        source_id=source_id,
        source_revision=resource.digest,
        coordinate_contract=policy.coordinate_contract,
        provenance=tuple(
            entry for entry in provenance if not entry.startswith("source-path:")
        ),
        cell_tags=tuple(cell_tags),
    )
    surface = SurfaceModel.from_triangles(
        vertices,
        triangles,
        metadata,
        numeric_version=f"step-tess-{resource.digest[:16]}",
    )
    qualifiers = {
        "schema": schema,
        "artifact-sha256": resource.digest,
        "source-length-unit": unit_symbol,
        "face-groups": str(len(face_groups)),
        **({"compressed": "gzip"} if compressed else {}),
    }
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "step-tessellated",
        "phydrax-surface",
        source_id=source_id,
        target_id=surface.model_id,
        stage="host-import",
        source_profile=AdapterFormatProfile("step-tessellated", qualifiers=qualifiers),
        target_profile=AdapterFormatProfile(
            "phydrax-surface",
            qualifiers={"coordinate-contract": policy.coordinate_contract.spatial_id},
        ),
        coordinate_mapping=(
            f"source length unit {unit_symbol} -> {policy.coordinate_contract.length_unit.symbol}",
        ),
        preserved_fields=(
            "tessellated vertices",
            "triangle connectivity",
            "face groups",
            "units",
        ),
    )
    return StepTessellatedImportResult(
        surface,
        tuple(face_groups),
        schema,
        unit_symbol,
        source_id,
        provenance,
        report,
    )


@checked
def decode_step_tessellated_bytes(
    data: bytes,
    policy: CadImportPolicy,
    /,
    *,
    source_path: str | None = None,
) -> StepTessellatedImportResult:
    """Decode AP242 tessellated STEP (or gzip-compressed .stpz) bytes."""
    resource = CadResource(data, hashlib.sha256(data).hexdigest(), source_path)
    try:
        return _decode_tessellated_resource(resource, policy)
    except CadInterchangeError:
        raise
    except (IndexError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise refuse(
            "malformed", "DATA", f"Invalid AP242 tessellated STEP record: {error}"
        ) from error


@checked
def read_step_tessellated(
    path: str | os.PathLike[str],
    policy: CadImportPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str],
) -> StepTessellatedImportResult:
    """Read an AP242 tessellated STEP (or .stpz) file beneath trusted_root."""
    with _read_confined_resource(path, trusted_root) as resource:
        try:
            return _decode_tessellated_resource(resource, policy)
        except CadInterchangeError:
            raise
        except (IndexError, KeyError, TypeError, ValueError, OverflowError) as error:
            raise refuse(
                "malformed", "DATA", f"Invalid AP242 tessellated STEP record: {error}"
            ) from error


def _write_tessellated_units(lines: list[str], unit: UnitDefinition, /) -> int:
    def add(body: str) -> int:
        lines.append(body)
        return len(lines)

    scale = unit.scale_to_reference
    prefix = si_prefix_for(scale)
    if prefix is not None:
        prefix_text = "$" if prefix == "" else f".{prefix}."
        length = add(f"( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({prefix_text},.METRE.) )")
    else:
        meter = add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )")
        measure = add(
            f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({_real(float(scale))}),#{meter})"
        )
        exponents = add("DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)")
        length = add(
            f"( CONVERSION_BASED_UNIT({_string(unit.symbol)},#{measure}) "
            f"LENGTH_UNIT() NAMED_UNIT(#{exponents}) )"
        )
    angle = add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    solid_angle = add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    return add(
        "( GEOMETRIC_REPRESENTATION_CONTEXT(3) "
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle})) "
        "REPRESENTATION_CONTEXT('','') )"
    )


def _group_triangles_by_tag(
    faces: np.ndarray, cell_tags: Sequence[str], /
) -> list[tuple[str, np.ndarray]]:
    if not cell_tags:
        return [("surface", faces)]
    order: list[str] = []
    buckets: dict[str, list[int]] = {}
    for tri_idx, tag in enumerate(cell_tags):
        if tag not in buckets:
            order.append(tag)
            buckets[tag] = []
        buckets[tag].append(tri_idx)
    return [(tag, faces[np.asarray(buckets[tag], dtype=np.int64)]) for tag in order]


def _encode_step_tessellated(
    vertices: np.ndarray,
    faces: np.ndarray,
    cell_tags: Sequence[str],
    closed: bool,
    schema: StepSchema,
    unit: UnitDefinition,
    /,
) -> str:
    lines: list[str] = []

    def add(body: str) -> int:
        lines.append(body)
        return len(lines)

    context = _write_tessellated_units(lines, unit)
    origin = add("CARTESIAN_POINT('',(0.,0.,0.))")
    z_dir = add("DIRECTION('',(0.,0.,1.))")
    x_dir = add("DIRECTION('',(1.,0.,0.))")
    axis = add(f"AXIS2_PLACEMENT_3D('',#{origin},#{z_dir},#{x_dir})")
    coord_tuples = ",".join(
        f"({_real(x)},{_real(y)},{_real(z)})" for x, y, z in vertices.tolist()
    )
    n_verts = vertices.shape[0]
    coords_id = add(f"COORDINATES_LIST('',{n_verts},({coord_tuples}))")
    face_ids: list[int] = []
    for tag, group_faces in _group_triangles_by_tag(faces, cell_tags):
        tri_tuples = ",".join(
            f"({a + 1},{b + 1},{c + 1})" for a, b, c in group_faces.tolist()
        )
        face_ids.append(
            add(
                f"TRIANGULATED_FACE({_string(tag)},#{coords_id},{n_verts},(),$,(),({tri_tuples}))"
            )
        )
    container = "TESSELLATED_SOLID" if closed else "TESSELLATED_SHELL"
    shape_id = add(f"{container}('',{_refs(face_ids)},$)")
    add(f"TESSELLATED_SHAPE_REPRESENTATION('',(#{axis},#{shape_id}),#{context})")
    schema_id, _, _, _ = _SCHEMA_IDENTIFIERS[schema]
    header = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('phydrax AP242 tessellated surface'),'2;1');\n"
        "FILE_NAME('phydrax-tessellated','1970-01-01T00:00:00',(''),(''),'phydrax','phydrax','');\n"
        f"FILE_SCHEMA(({_string(schema_id)}));\nENDSEC;\nDATA;\n"
    )
    body = "".join(f"#{idx}={line};\n" for idx, line in enumerate(lines, start=1))
    return header + body + "ENDSEC;\nEND-ISO-10303-21;\n"


@checked
def write_step_tessellated(
    path: str | os.PathLike[str],
    surface: SurfaceModel,
    /,
    *,
    schema: StepSchema = "AP242",
    compressed: bool | None = None,
    unit: UnitDefinition | None = None,
    mode: PublicationMode = "exclusive",
) -> StepTessellatedExportResult:
    """Write a SurfaceModel as ISO 10303-21 AP242 tessellated geometry."""
    schema_ = parse(schema, StepSchema, "schema")
    if compressed is not None and not isinstance(compressed, bool):
        raise TypeError(
            f"write_step_tessellated.compressed must be bool or None; got {type(compressed).__name__}"
        )
    source_unit = surface.metadata.coordinate_contract.length_unit
    target_unit = source_unit if unit is None else unit
    if not isinstance(target_unit, UnitDefinition):
        raise TypeError(
            f"write_step_tessellated.unit must be UnitDefinition or None; got {type(target_unit).__name__}"
        )
    if target_unit.dimension != LENGTH:
        raise ValueError(
            f"write_step_tessellated.unit must have length dimension; got {target_unit.dimension!r}"
        )
    scale = float(conversion_factor(source_unit, target_unit))
    vertices = np.asarray(surface.mesh.coordinates, dtype=np.float64) * scale
    faces = np.asarray(_surface_connectivity(surface.mesh).cell_vertices, dtype=np.int64)[
        :, :3
    ]
    audit = surface.audit(
        SurfaceAuditPolicy(require_closed=True, require_outward_orientation=False)
    )
    closed = bool(np.asarray(audit.valid))
    text = _encode_step_tessellated(
        vertices, faces, surface.metadata.cell_tags, closed, schema_, target_unit
    )
    raw_bytes = text.encode("ascii")
    is_compressed = (
        Path(path).suffix.lower() == ".stpz" if compressed is None else compressed
    )
    data = compress_step_payload(raw_bytes) if is_compressed else raw_bytes
    digest = hashlib.sha256(data).hexdigest()
    publish_bytes(path, data, maximum_bytes=len(data), mode=mode)
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "phydrax-surface",
        "step-tessellated",
        source_id=surface.model_id,
        target_id=digest,
        stage="host-export",
        source_profile=AdapterFormatProfile(
            "phydrax-surface",
            qualifiers={
                "coordinate-contract": surface.metadata.coordinate_contract.spatial_id
            },
        ),
        target_profile=AdapterFormatProfile(
            "step-tessellated",
            qualifiers={
                "schema": schema_,
                "length-unit": target_unit.symbol,
                "container": "TESSELLATED_SOLID" if closed else "TESSELLATED_SHELL",
                **({"compressed": "gzip"} if is_compressed else {}),
            },
        ),
        coordinate_mapping=(
            f"source length unit {source_unit.symbol} -> {target_unit.symbol}",
        ),
        preserved_fields=(
            "tessellated vertices",
            "triangle connectivity",
            "face groups",
            "units",
        ),
    )
    return StepTessellatedExportResult(
        Path(path).expanduser().resolve(),
        schema_,
        int(faces.shape[0]),
        int(vertices.shape[0]),
        is_compressed,
        report,
    )


__all__ = [
    "StepTessellatedExportResult",
    "StepTessellatedFaceGroup",
    "StepTessellatedImportResult",
    "decode_step_tessellated_bytes",
    "read_step_tessellated",
    "write_step_tessellated",
]
