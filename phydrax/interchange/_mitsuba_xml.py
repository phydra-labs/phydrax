#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Zero-dependency bounded Mitsuba 3 XML RF/optics scene interchange adapter.

Reads and writes Mitsuba 3 ``<scene>`` XML descriptions together with external
``.ply`` / ``.obj`` surface meshes via Phydrax's native surface codecs,
enforcing strict ``trusted_root`` containment, XXE/entity-safe bounded XML
decoding (:func:`phydrax._document_resource.decode_xml_resource`), cumulative
byte/node/depth budgets, atomic publication (:func:`phydrax._publication.publish_bytes`),
and explicit :class:`AdapterReport` loss accounting.

Lowers cleanly into :class:`phydrax.electromagnetics.propagation.PropagationScene`.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import assert_never, final, get_args, Literal, Never, TypeAliasType

import equinox as eqx
import numpy as np

from .._document_resource import decode_xml_resource
from .._external_resource import (
    account_bounded_resource,
    bounded_resource_from_bytes,
    BoundedResource,
    read_bounded_resource,
    ResourceLimits,
    ResourceManifest,
    ResourceReadError,
)
from .._fingerprint import array_bytes_digest, canonical_fingerprint
from .._physical import SpatialCoordinateContract
from .._publication import PublicationMode, PublicationReceipt, publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..electromagnetics.propagation._materials import (
    builtin_itu_rf_material,
    ITUMaterialName,
    RFMaterialSpec,
    ScatteringPatternKind,
)
from ..electromagnetics.propagation._scene import (
    build_propagation_scene,
    PropagationScene,
    TransceiverPlacement,
)
from ..geometry._surface_hash import SpatialSurfaceHashConfig
from ..geometry._wedges import WedgeExtractionPolicy
from ..typing import (
    as_host_array,
    checked,
    ConvertibleToArray,
    Dim,
    HostFloat64,
    HostInt32,
    parse,
    Scope,
    Size,
)
from ._mesh_surface_formats import (
    decode_obj_bytes,
    decode_ply_bytes,
    encode_obj_bytes,
    encode_ply_bytes,
)
from ._mesh_table import NativeCellBlock, NativeMeshData
from ._report import (
    _AdapterLossCategory,
    AdapterCapability,
    AdapterError,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterRequirement,
    AdapterStatus,
)
from ._usd_common import relative_target_for_root


type MitsubaShapeKind = Literal["ply", "obj", "rectangle", "cube", "inline-mesh"]
type MitsubaMeshFormat = Literal["ply", "obj"]
type MitsubaBSDFKind = Literal[
    "itu-radio-material",
    "radio-material",
    "twosided",
    "diffuse",
    "conductor",
    "dielectric",
    "custom",
]
type MitsubaEndpointKind = Literal["emitter", "sensor"]

DEFAULT_MITSUBA_LIMITS: ResourceLimits = ResourceLimits(
    max_bytes=64 * 1024 * 1024,
    max_depth=32,
    max_nodes=200_000,
    max_attributes=500_000,
    max_losses=4_096,
)

_CAP_MITSUBA_SCENE = AdapterCapability("mitsuba-xml.scene")
_CAP_MITSUBA_RADIO_MAT = AdapterCapability("mitsuba-xml.radio-materials")
_CAP_MITSUBA_MESH = AdapterCapability("mitsuba-xml.mesh-shapes")
_CAP_ID_UNKNOWN = AdapterCapability("mitsuba-xml.unsupported-element").capability_id


def _literal_values(alias: object, /) -> frozenset[str]:
    target = alias.__value__ if isinstance(alias, TypeAliasType) else alias
    return frozenset(str(item) for item in get_args(target))


_ITU_MATERIAL_SET: frozenset[str] = _literal_values(ITUMaterialName)
_SCATTERING_SET: frozenset[str] = _literal_values(ScatteringPatternKind)
_BSDF_KIND_SET: frozenset[str] = _literal_values(MitsubaBSDFKind)
_MESH_FORMAT_SET: frozenset[str] = _literal_values(MitsubaMeshFormat)
_VAR_PATTERN: re.Pattern[str] = re.compile(r"\$([A-Za-z_][A-Za-z0-9_-]*)")
_RAD_PER_DEG: float = math.pi / 180.0


class MitsubaVertexDim(Dim, minimum=3):
    """Vertex count of one Mitsuba shape mesh."""


class MitsubaTriangleDim(Dim, minimum=1):
    """Triangle count of one Mitsuba shape mesh."""


class MitsubaAdapterError(AdapterError):
    """Fail-closed Mitsuba XML scene interchange error retaining its report."""

    report: AdapterReport | None

    def __init__(
        self,
        status: AdapterStatus,
        message: str,
        /,
        *,
        report: AdapterReport | None = None,
    ) -> None:
        self.report = report
        super().__init__(status, message)


def _fail(status: AdapterStatus, message: str, /) -> Never:
    raise MitsubaAdapterError(status, message)


def _resource_failure(error: ResourceReadError, /) -> Never:
    status = (
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        if error.reason == "policy"
        else AdapterStatus.INCONSISTENT_SOURCE
        if error.reason == "inconsistent"
        else AdapterStatus.MALFORMED_SOURCE
    )
    raise MitsubaAdapterError(status, str(error)) from error


def _finite_float(value: object, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _nonempty_str(value: str, name: str, /) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be non-empty.")
    return cleaned


def _safe_relative_posix(path_text: str, name: str, /) -> str:
    cleaned = _nonempty_str(path_text, name).replace("\\", "/")
    if cleaned.startswith("/") or "://" in cleaned or ":" in cleaned.split("/", 1)[0]:
        raise ValueError(f"{name} must be a safe relative path; got {path_text!r}.")
    parts = PurePosixPath(cleaned).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(
            f"{name} must not contain traversal segments; got {path_text!r}."
        )
    return "/".join(parts)


def _normalize_itu_name(raw: str, /) -> str:
    cleaned = raw.strip().lower().replace("-", "_")
    for prefix in ("mat_itu_", "itu_", "rf_"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


# ---------------------------------------------------------------------------
# Canonical analytic primitive meshes (Mitsuba 3 unit conventions).
# ---------------------------------------------------------------------------


def _canonical_rectangle_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Mitsuba canonical rectangle in ``z = 0`` spanning ``[-1, 1]^2``."""
    verts = np.asarray(
        (
            (-1.0, -1.0, 0.0),
            (1.0, -1.0, 0.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0),
        ),
        dtype=np.float64,
    )
    tris = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    return verts, tris


def _canonical_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Mitsuba canonical outward-oriented cube spanning ``[-1, 1]^3``."""
    verts = np.asarray(
        (
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    tris = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (0, 4, 7),
            (0, 7, 3),
            (1, 2, 6),
            (1, 6, 5),
        ),
        dtype=np.int32,
    )
    return verts, tris


# ---------------------------------------------------------------------------
# Immutable Mitsuba XML scene data models.
# ---------------------------------------------------------------------------


@final
class MitsubaTransform(StrictModule, NonTrainableState):
    """4x4 homogeneous affine transform matrix (column-vector convention)."""

    __strict_contract__ = True

    matrix: HostFloat64[Literal[4], Literal[4]]
    transform_id: str = eqx.field(static=True)

    def __init__(self, matrix: ConvertibleToArray | None = None, /) -> None:
        raw = (
            np.eye(4, dtype=np.float64)
            if matrix is None
            else np.array(matrix, dtype=np.float64, copy=True)
        )
        mat = as_host_array(raw, HostFloat64[Literal[4], Literal[4]], "matrix")
        if not np.all(np.isfinite(mat)):
            raise ValueError("MitsubaTransform matrix must be finite.")
        mat.setflags(write=False)
        self.matrix = mat
        self.transform_id = canonical_fingerprint(
            {"kind": "mitsuba-transform", "matrix": array_bytes_digest(mat)}
        )

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.matrix, np.eye(4, dtype=np.float64), atol=1.0e-12))

    @property
    def translation(self) -> tuple[float, float, float]:
        return (
            float(self.matrix[0, 3]),
            float(self.matrix[1, 3]),
            float(self.matrix[2, 3]),
        )

    def apply_points(self, points: ConvertibleToArray, /) -> np.ndarray:
        """Transform ``(N, 3)`` points via ``p_world = M[:3, :3] @ p + M[:3, 3]``."""
        pts = np.asarray(points, dtype=np.float64)
        return pts @ self.matrix[:3, :3].T + self.matrix[:3, 3][None, :]


@final
class MitsubaRadioMaterial(StrictModule, NonTrainableState):
    """Mitsuba ``<bsdf>`` RF/radio material descriptor."""

    material_id: str = eqx.field(static=True)
    bsdf_kind: MitsubaBSDFKind = eqx.field(static=True)
    itu_type: str | None = eqx.field(static=True)
    relative_permittivity: float | None = eqx.field(static=True)
    conductivity_s_m: float | None = eqx.field(static=True)
    thickness_m: float = eqx.field(static=True)
    scattering_coefficient: float = eqx.field(static=True)
    xpd_coefficient: float = eqx.field(static=True)
    scattering_pattern: ScatteringPatternKind = eqx.field(static=True)
    color_rgb: tuple[float, float, float] | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        material_id: str,
        /,
        *,
        bsdf_kind: MitsubaBSDFKind = "itu-radio-material",
        itu_type: str | None = None,
        relative_permittivity: float | None = None,
        conductivity_s_m: float | None = None,
        thickness_m: float = 0.2,
        scattering_coefficient: float = 0.0,
        xpd_coefficient: float = 0.0,
        scattering_pattern: ScatteringPatternKind = "lambertian",
        color_rgb: Sequence[float] | None = None,
    ) -> None:
        mid = _nonempty_str(material_id, "material_id")
        kind = parse(bsdf_kind, MitsubaBSDFKind, "bsdf_kind")
        pattern = parse(scattering_pattern, ScatteringPatternKind, "scattering_pattern")
        itu_clean = None if itu_type is None else _normalize_itu_name(itu_type)
        eps: float | None = None
        if relative_permittivity is not None:
            eps = _finite_float(relative_permittivity, "relative_permittivity")
            if eps <= 0.0:
                raise ValueError("relative_permittivity must be strictly positive.")
        cond: float | None = None
        if conductivity_s_m is not None:
            cond = _finite_float(conductivity_s_m, "conductivity_s_m")
            if cond < 0.0:
                raise ValueError("conductivity_s_m must be nonnegative.")
        thick = _finite_float(thickness_m, "thickness_m")
        if thick < 0.0:
            raise ValueError("thickness_m must be nonnegative.")
        scat = _finite_float(scattering_coefficient, "scattering_coefficient")
        if scat < 0.0 or scat > 1.0:
            raise ValueError("scattering_coefficient must lie in [0, 1].")
        xpd = _finite_float(xpd_coefficient, "xpd_coefficient")
        if xpd < 0.0 or xpd > 1.0:
            raise ValueError("xpd_coefficient must lie in [0, 1].")
        rgb_tuple: tuple[float, float, float] | None = None
        if color_rgb is not None:
            arr = np.asarray(color_rgb, dtype=np.float64)
            if arr.shape != (3,) or not np.all(np.isfinite(arr)):
                raise ValueError("color_rgb must be a finite 3-tuple.")
            rgb_tuple = (float(arr[0]), float(arr[1]), float(arr[2]))

        self.material_id = mid
        self.bsdf_kind = kind
        self.itu_type = itu_clean
        self.relative_permittivity = eps
        self.conductivity_s_m = cond
        self.thickness_m = thick
        self.scattering_coefficient = scat
        self.xpd_coefficient = xpd
        self.scattering_pattern = pattern
        self.color_rgb = rgb_tuple
        self.spec_id = canonical_fingerprint(
            {
                "kind": "mitsuba-radio-material",
                "material_id": mid,
                "bsdf_kind": kind,
                "itu_type": itu_clean,
                "relative_permittivity": eps,
                "conductivity_s_m": cond,
                "thickness_m": thick,
                "scattering_coefficient": scat,
                "xpd_coefficient": xpd,
                "scattering_pattern": pattern,
                "color_rgb": None if rgb_tuple is None else list(rgb_tuple),
            }
        )

    def to_rf_material(
        self, default_material: ITUMaterialName = "concrete", /
    ) -> RFMaterialSpec:
        """Lower this Mitsuba material descriptor into a canonical ``RFMaterialSpec``."""
        def_mat = parse(default_material, ITUMaterialName, "default_material")
        candidate = self.itu_type or _normalize_itu_name(self.material_id)
        if candidate == "pec":
            return RFMaterialSpec(
                is_pec=True,
                thickness_m=self.thickness_m,
                scattering_coefficient=self.scattering_coefficient,
                xpd_coefficient=self.xpd_coefficient,
                scattering_pattern=self.scattering_pattern,
                name=self.material_id,
                provenance="mitsuba-xml-pec",
            )
        if candidate in _ITU_MATERIAL_SET and self.relative_permittivity is None:
            itu = parse(candidate, ITUMaterialName, "itu_type")
            return builtin_itu_rf_material(
                itu,
                thickness_m=self.thickness_m,
                scattering_coefficient=self.scattering_coefficient,
                xpd_coefficient=self.xpd_coefficient,
                scattering_pattern=self.scattering_pattern,
            )
        if self.relative_permittivity is not None or self.conductivity_s_m is not None:
            return RFMaterialSpec(
                permittivity_a=(
                    1.0
                    if self.relative_permittivity is None
                    else self.relative_permittivity
                ),
                permittivity_b=0.0,
                conductivity_c=(
                    0.0 if self.conductivity_s_m is None else self.conductivity_s_m
                ),
                conductivity_d=0.0,
                thickness_m=self.thickness_m,
                scattering_coefficient=self.scattering_coefficient,
                xpd_coefficient=self.xpd_coefficient,
                scattering_pattern=self.scattering_pattern,
                name=self.material_id,
                provenance="mitsuba-xml-radio-material",
            )
        match self.bsdf_kind:
            case "conductor":
                return builtin_itu_rf_material(
                    "metal",
                    thickness_m=self.thickness_m,
                    scattering_coefficient=self.scattering_coefficient,
                    xpd_coefficient=self.xpd_coefficient,
                    scattering_pattern=self.scattering_pattern,
                )
            case "dielectric":
                return builtin_itu_rf_material(
                    "glass",
                    thickness_m=self.thickness_m,
                    scattering_coefficient=self.scattering_coefficient,
                    xpd_coefficient=self.xpd_coefficient,
                    scattering_pattern=self.scattering_pattern,
                )
            case (
                "itu-radio-material"
                | "radio-material"
                | "twosided"
                | "diffuse"
                | "custom"
            ):
                base = builtin_itu_rf_material(def_mat)
                return RFMaterialSpec(
                    permittivity_a=base.permittivity_a,
                    permittivity_b=base.permittivity_b,
                    conductivity_c=base.conductivity_c,
                    conductivity_d=base.conductivity_d,
                    thickness_m=self.thickness_m,
                    scattering_coefficient=self.scattering_coefficient,
                    xpd_coefficient=self.xpd_coefficient,
                    scattering_pattern=self.scattering_pattern,
                    name=self.material_id,
                    provenance=f"mitsuba-xml-default:{def_mat}",
                )
            case _ as unreachable:
                assert_never(unreachable)


@final
class MitsubaShapeEntry(StrictModule, NonTrainableState):
    """One Mitsuba ``<shape>`` entry with local geometry, transform, and material."""

    __strict_contract__ = True

    vertices: HostFloat64[MitsubaVertexDim, Literal[3]]
    triangles: HostInt32[MitsubaTriangleDim, Literal[3]]
    to_world: MitsubaTransform
    shape_id: str = eqx.field(static=True)
    shape_kind: MitsubaShapeKind = eqx.field(static=True)
    material_ref: str = eqx.field(static=True)
    filename: str | None = eqx.field(static=True)
    face_normals: bool = eqx.field(static=True)
    vertex_count: Size[MitsubaVertexDim] = eqx.field(static=True)
    triangle_count: Size[MitsubaTriangleDim] = eqx.field(static=True)
    entry_id: str = eqx.field(static=True)

    def __init__(
        self,
        shape_id: str,
        shape_kind: MitsubaShapeKind,
        vertices: ConvertibleToArray,
        triangles: ConvertibleToArray,
        /,
        *,
        material_ref: str = "itu_concrete",
        to_world: MitsubaTransform | None = None,
        filename: str | None = None,
        face_normals: bool = True,
    ) -> None:
        sid = _nonempty_str(shape_id, "shape_id")
        kind = parse(shape_kind, MitsubaShapeKind, "shape_kind")
        mref = _nonempty_str(material_ref, "material_ref")
        if to_world is not None and not isinstance(to_world, MitsubaTransform):
            raise TypeError("to_world must be a MitsubaTransform or None.")
        if not isinstance(face_normals, bool):
            raise TypeError("face_normals must be a bool.")
        fname = None if filename is None else _safe_relative_posix(filename, "filename")
        scope = Scope()
        verts = as_host_array(
            np.array(vertices, dtype=np.float64, copy=True),
            HostFloat64[MitsubaVertexDim, Literal[3]],
            "vertices",
            scope=scope,
        )
        if not np.all(np.isfinite(verts)):
            raise ValueError("MitsubaShapeEntry vertices must be finite.")
        raw_tris = np.asarray(triangles)
        if np.issubdtype(raw_tris.dtype, np.bool_) or not np.issubdtype(
            raw_tris.dtype, np.integer
        ):
            raise TypeError("triangles must be an integer array.")
        if np.any(raw_tris < 0) or np.any(raw_tris >= min(verts.shape[0], 2**31)):
            raise ValueError("triangles contains out-of-range vertex indices.")
        tris = as_host_array(
            np.array(raw_tris, dtype=np.int32, copy=True),
            HostInt32[MitsubaTriangleDim, Literal[3]],
            "triangles",
            scope=scope,
        )
        verts.setflags(write=False)
        tris.setflags(write=False)
        xform = MitsubaTransform() if to_world is None else to_world

        self.vertices = verts
        self.triangles = tris
        self.to_world = xform
        self.shape_id = sid
        self.shape_kind = kind
        self.material_ref = mref
        self.filename = fname
        self.face_normals = face_normals
        self.vertex_count = verts.shape[0]
        self.triangle_count = tris.shape[0]
        self.entry_id = canonical_fingerprint(
            {
                "kind": "mitsuba-shape-entry",
                "shape_id": sid,
                "shape_kind": kind,
                "material_ref": mref,
                "filename": fname,
                "face_normals": face_normals,
                "to_world": xform.transform_id,
                "vertices": array_bytes_digest(verts),
                "triangles": array_bytes_digest(tris),
            }
        )

    def world_vertices(self) -> np.ndarray:
        """Return ``(vertex_count, 3)`` vertices transformed by ``to_world``."""
        return self.to_world.apply_points(self.vertices)


@final
class MitsubaEndpointMetadata(StrictModule, NonTrainableState):
    """Metadata captured from a Mitsuba ``<emitter>`` or ``<sensor>`` element."""

    endpoint_id: str = eqx.field(static=True)
    kind: MitsubaEndpointKind = eqx.field(static=True)
    plugin_type: str = eqx.field(static=True)
    to_world: MitsubaTransform
    properties: tuple[tuple[str, str], ...] = eqx.field(static=True)
    endpoint_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        endpoint_id: str,
        kind: MitsubaEndpointKind,
        plugin_type: str,
        /,
        *,
        to_world: MitsubaTransform | None = None,
        properties: Mapping[str, str] | Sequence[tuple[str, str]] = (),
    ) -> None:
        eid = _nonempty_str(endpoint_id, "endpoint_id")
        ekind = parse(kind, MitsubaEndpointKind, "kind")
        ptype = _nonempty_str(plugin_type, "plugin_type")
        if to_world is not None and not isinstance(to_world, MitsubaTransform):
            raise TypeError("to_world must be a MitsubaTransform or None.")
        raw_props = (
            list(properties.items())
            if isinstance(properties, Mapping)
            else list(properties)
        )
        prop_pairs = tuple(
            sorted((_nonempty_str(str(k), "property key"), str(v)) for k, v in raw_props)
        )
        xform = MitsubaTransform() if to_world is None else to_world
        self.endpoint_id = eid
        self.kind = ekind
        self.plugin_type = ptype
        self.to_world = xform
        self.properties = prop_pairs
        self.endpoint_fingerprint = canonical_fingerprint(
            {
                "kind": "mitsuba-endpoint-metadata",
                "endpoint_id": eid,
                "endpoint_kind": ekind,
                "plugin_type": ptype,
                "to_world": xform.transform_id,
                "properties": [list(p) for p in prop_pairs],
            }
        )

    @property
    def position(self) -> tuple[float, float, float]:
        return self.to_world.translation


@final
class MitsubaSceneDocument(StrictModule, NonTrainableState):
    """Canonical host-only Mitsuba 3 XML scene document."""

    version: str = eqx.field(static=True)
    materials: tuple[MitsubaRadioMaterial, ...]
    shapes: tuple[MitsubaShapeEntry, ...]
    emitters: tuple[MitsubaEndpointMetadata, ...]
    sensors: tuple[MitsubaEndpointMetadata, ...]
    resource_manifest: ResourceManifest | None = eqx.field(static=True)
    document_id: str = eqx.field(static=True)

    def __init__(
        self,
        shapes: Sequence[MitsubaShapeEntry],
        /,
        *,
        materials: Sequence[MitsubaRadioMaterial] = (),
        emitters: Sequence[MitsubaEndpointMetadata] = (),
        sensors: Sequence[MitsubaEndpointMetadata] = (),
        version: str = "3.0.0",
        resource_manifest: ResourceManifest | None = None,
    ) -> None:
        shape_tuple = tuple(shapes)
        if not all(isinstance(s, MitsubaShapeEntry) for s in shape_tuple):
            raise TypeError("shapes must contain MitsubaShapeEntry values.")
        mat_tuple = tuple(materials)
        if not all(isinstance(m, MitsubaRadioMaterial) for m in mat_tuple):
            raise TypeError("materials must contain MitsubaRadioMaterial values.")
        em_tuple = tuple(emitters)
        if not all(isinstance(e, MitsubaEndpointMetadata) for e in em_tuple):
            raise TypeError("emitters must contain MitsubaEndpointMetadata values.")
        sen_tuple = tuple(sensors)
        if not all(isinstance(s, MitsubaEndpointMetadata) for s in sen_tuple):
            raise TypeError("sensors must contain MitsubaEndpointMetadata values.")
        if resource_manifest is not None and not isinstance(
            resource_manifest, ResourceManifest
        ):
            raise TypeError("resource_manifest must be a ResourceManifest or None.")
        ver = _nonempty_str(version, "version")
        if len({s.shape_id for s in shape_tuple}) != len(shape_tuple):
            raise ValueError("MitsubaSceneDocument shape_id values must be unique.")
        if len({m.material_id for m in mat_tuple}) != len(mat_tuple):
            raise ValueError("MitsubaSceneDocument material_id values must be unique.")

        sorted_mats = tuple(sorted(mat_tuple, key=lambda item: item.material_id))
        sorted_shapes = tuple(sorted(shape_tuple, key=lambda item: item.shape_id))
        sorted_emitters = tuple(sorted(em_tuple, key=lambda item: item.endpoint_id))
        sorted_sensors = tuple(sorted(sen_tuple, key=lambda item: item.endpoint_id))
        self.version = ver
        self.materials = sorted_mats
        self.shapes = sorted_shapes
        self.emitters = sorted_emitters
        self.sensors = sorted_sensors
        self.resource_manifest = resource_manifest
        self.document_id = canonical_fingerprint(
            {
                "kind": "mitsuba-scene-document",
                "version": ver,
                "materials": [m.spec_id for m in sorted_mats],
                "shapes": [s.entry_id for s in sorted_shapes],
                "emitters": [e.endpoint_fingerprint for e in sorted_emitters],
                "sensors": [s.endpoint_fingerprint for s in sorted_sensors],
            }
        )

    def to_propagation_scene(
        self,
        tx_placements: Sequence[TransceiverPlacement] = (),
        rx_placements: Sequence[TransceiverPlacement] = (),
        /,
        *,
        material_overrides: Mapping[str, RFMaterialSpec] | None = None,
        default_material: ITUMaterialName = "concrete",
        wedge_policy: WedgeExtractionPolicy | None = None,
        coordinate_contract: SpatialCoordinateContract | None = None,
        hash_config: SpatialSurfaceHashConfig | None = None,
    ) -> PropagationScene:
        """Lower this Mitsuba XML scene directly into a Wave 4 ``PropagationScene``."""
        def_mat = parse(default_material, ITUMaterialName, "default_material")
        if not self.shapes:
            raise ValueError("MitsubaSceneDocument contains no shapes to lower.")
        mat_by_id = {mat.material_id: mat for mat in self.materials}

        verts_list: list[np.ndarray] = []
        tris_list: list[np.ndarray] = []
        mat_ids_list: list[np.ndarray] = []
        obj_ids_list: list[np.ndarray] = []
        rf_materials: list[RFMaterialSpec] = []
        mat_slot_by_ref: dict[str, int] = {}
        v_offset = 0

        for obj_idx, shape in enumerate(self.shapes):
            world_v = shape.world_vertices()
            tris = shape.triangles + np.int32(v_offset)
            slot = mat_slot_by_ref.get(shape.material_ref)
            if slot is None:
                slot = len(rf_materials)
                mat_slot_by_ref[shape.material_ref] = slot
                rf_materials.append(
                    _resolve_shape_rf_material(
                        shape.material_ref, mat_by_id, material_overrides, def_mat
                    )
                )
            verts_list.append(world_v)
            tris_list.append(tris)
            mat_ids_list.append(np.full((tris.shape[0],), slot, dtype=np.int32))
            obj_ids_list.append(np.full((tris.shape[0],), obj_idx, dtype=np.int32))
            v_offset += world_v.shape[0]

        return build_propagation_scene(
            np.vstack(verts_list),
            np.vstack(tris_list),
            tuple(rf_materials),
            np.concatenate(mat_ids_list),
            face_object_ids=np.concatenate(obj_ids_list),
            wedge_policy=wedge_policy,
            transmitters=tx_placements,
            receivers=rx_placements,
            coordinate_contract=coordinate_contract,
            hash_config=hash_config,
        )


def _resolve_shape_rf_material(
    ref: str,
    mat_by_id: Mapping[str, MitsubaRadioMaterial],
    overrides: Mapping[str, RFMaterialSpec] | None,
    default_material: ITUMaterialName,
    /,
) -> RFMaterialSpec:
    if overrides is not None:
        if ref in overrides:
            return overrides[ref]
        norm = _normalize_itu_name(ref)
        if norm in overrides:
            return overrides[norm]
    mat_desc = mat_by_id.get(ref)
    if mat_desc is not None:
        return mat_desc.to_rf_material(default_material)
    norm = _normalize_itu_name(ref)
    if norm in _ITU_MATERIAL_SET:
        return builtin_itu_rf_material(parse(norm, ITUMaterialName, "material_ref"))
    return MitsubaRadioMaterial(ref).to_rf_material(default_material)


# ---------------------------------------------------------------------------
# XML transform, BSDF, shape, and endpoint parsers.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _LossCollector:
    max_losses: int
    items: list[AdapterLoss]

    def record(
        self,
        path: str,
        rationale: str,
        category: _AdapterLossCategory,
        changes_interpretation: bool,
    ) -> None:
        if len(self.items) >= self.max_losses:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Mitsuba XML loss count exceeds max_losses={self.max_losses}.",
            )
        self.items.append(
            AdapterLoss(
                path,
                "import",
                category,
                rationale,
                changes_interpretation=changes_interpretation,
                affected_capability_ids=(_CAP_ID_UNKNOWN,),
            )
        )


def _substitute_defaults(text: str, defaults: Mapping[str, str], /) -> str:
    if "$" not in text:
        return text
    return _VAR_PATTERN.sub(lambda m: defaults.get(m.group(1), m.group(0)), text)


def _parse_float_tokens(text: str, expected: int, owner: str, /) -> list[float]:
    cleaned = text.replace(",", " ").strip()
    parts = cleaned.split()
    if len(parts) != expected:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Expected {expected} numeric tokens for {owner}; got {len(parts)}.",
        )
    out: list[float] = []
    for token in parts:
        try:
            val = float(token)
        except ValueError as error:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Malformed numeric token {token!r} in {owner}: {error}",
            )
        if not math.isfinite(val):
            _fail(AdapterStatus.MALFORMED_SOURCE, f"Non-finite number in {owner}.")
        out.append(val)
    return out


def _parse_vec3_attrs(
    elem: ET.Element, defaults: Mapping[str, str], default_scalar: float, /
) -> np.ndarray:
    val_attr = elem.get("value")
    if val_attr is not None:
        sub = _substitute_defaults(val_attr, defaults)
        tokens = sub.replace(",", " ").split()
        if len(tokens) == 1:
            v = _parse_float_tokens(sub, 1, f"<{elem.tag}>")[0]
            return np.asarray((v, v, v), dtype=np.float64)
        return np.asarray(_parse_float_tokens(sub, 3, f"<{elem.tag}>"), dtype=np.float64)
    x_s = _substitute_defaults(elem.get("x", str(default_scalar)), defaults)
    y_s = _substitute_defaults(elem.get("y", str(default_scalar)), defaults)
    z_s = _substitute_defaults(elem.get("z", str(default_scalar)), defaults)
    return np.asarray(
        (
            _parse_float_tokens(x_s, 1, f"<{elem.tag} x>")[0],
            _parse_float_tokens(y_s, 1, f"<{elem.tag} y>")[0],
            _parse_float_tokens(z_s, 1, f"<{elem.tag} z>")[0],
        ),
        dtype=np.float64,
    )


def _axis_angle_matrix4(axis: np.ndarray, angle_deg: float, /) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, "Mitsuba <rotate> axis must be nonzero.")
    u = axis / norm
    rad = angle_deg * _RAD_PER_DEG
    c, s = math.cos(rad), math.sin(rad)
    t = 1.0 - c
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    rot = np.asarray(
        (
            (t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy),
            (t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux),
            (t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c),
        ),
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    return mat


def _lookat_matrix4(
    origin: np.ndarray, target: np.ndarray, up: np.ndarray, /
) -> np.ndarray:
    fwd = target - origin
    f_norm = float(np.linalg.norm(fwd))
    if f_norm <= 0.0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE, "Mitsuba <lookat> origin and target coincide."
        )
    d = fwd / f_norm
    left = np.cross(up, d)
    l_norm = float(np.linalg.norm(left))
    if l_norm <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, "Mitsuba <lookat> up vector is collinear.")
    left = left / l_norm
    true_up = np.cross(d, left)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = left
    mat[:3, 1] = true_up
    mat[:3, 2] = d
    mat[:3, 3] = origin
    return mat


def _parse_transform_element(
    elem: ET.Element | None,
    defaults: Mapping[str, str],
    losses: _LossCollector,
    owner: str,
    /,
) -> MitsubaTransform:
    if elem is None:
        return MitsubaTransform()
    mat = np.eye(4, dtype=np.float64)
    for child in elem:
        tag = child.tag
        if tag == "matrix":
            raw = _substitute_defaults(child.get("value", ""), defaults)
            step = np.asarray(
                _parse_float_tokens(raw, 16, f"{owner}/matrix"), dtype=np.float64
            ).reshape((4, 4))
            mat = step @ mat
        elif tag == "translate":
            vec = _parse_vec3_attrs(child, defaults, 0.0)
            step = np.eye(4, dtype=np.float64)
            step[:3, 3] = vec
            mat = step @ mat
        elif tag == "scale":
            vec = _parse_vec3_attrs(child, defaults, 1.0)
            step = np.diag([float(vec[0]), float(vec[1]), float(vec[2]), 1.0])
            mat = step @ mat
        elif tag == "rotate":
            axis = _parse_vec3_attrs(child, defaults, 0.0)
            ang = _parse_float_tokens(
                _substitute_defaults(child.get("angle", "0"), defaults),
                1,
                f"{owner}/rotate",
            )[0]
            mat = _axis_angle_matrix4(axis, ang) @ mat
        elif tag == "lookat":
            orig = np.asarray(
                _parse_float_tokens(
                    _substitute_defaults(child.get("origin", "0 0 0"), defaults),
                    3,
                    f"{owner}/lookat/origin",
                ),
                dtype=np.float64,
            )
            tgt = np.asarray(
                _parse_float_tokens(
                    _substitute_defaults(child.get("target", "0 0 1"), defaults),
                    3,
                    f"{owner}/lookat/target",
                ),
                dtype=np.float64,
            )
            up = np.asarray(
                _parse_float_tokens(
                    _substitute_defaults(child.get("up", "0 1 0"), defaults),
                    3,
                    f"{owner}/lookat/up",
                ),
                dtype=np.float64,
            )
            mat = _lookat_matrix4(orig, tgt, up) @ mat
        else:
            losses.record(
                f"{owner}/transform/{tag}",
                f"Unsupported Mitsuba transform operation <{tag}> was ignored.",
                "dropped",
                True,
            )
    return MitsubaTransform(mat)


def _parse_bsdf_element(
    elem: ET.Element,
    defaults: Mapping[str, str],
    losses: _LossCollector,
    fallback_id: str,
    /,
) -> MitsubaRadioMaterial:
    mat_id = _substitute_defaults(elem.get("id", fallback_id), defaults)
    raw_type = _substitute_defaults(elem.get("type", "custom"), defaults).strip().lower()
    # Unwrap twosided wrapper when it contains an inner radio or surface BSDF.
    inner_bsdf = elem.find("bsdf")
    if raw_type == "twosided" and inner_bsdf is not None:
        inner = _parse_bsdf_element(inner_bsdf, defaults, losses, mat_id)
        return MitsubaRadioMaterial(
            mat_id,
            bsdf_kind=inner.bsdf_kind,
            itu_type=inner.itu_type,
            relative_permittivity=inner.relative_permittivity,
            conductivity_s_m=inner.conductivity_s_m,
            thickness_m=inner.thickness_m,
            scattering_coefficient=inner.scattering_coefficient,
            xpd_coefficient=inner.xpd_coefficient,
            scattering_pattern=inner.scattering_pattern,
            color_rgb=inner.color_rgb,
        )
    if raw_type in _BSDF_KIND_SET:
        bsdf_kind = parse(raw_type, MitsubaBSDFKind, "bsdf type")
    else:
        losses.record(
            f"/bsdf/{mat_id}/type/{raw_type}",
            f"Unknown Mitsuba BSDF type {raw_type!r} mapped to 'custom'.",
            "unsupported",
            True,
        )
        bsdf_kind = "custom"

    itu_type: str | None = None
    rel_eps: float | None = None
    cond: float | None = None
    thickness = 0.2
    scattering = 0.0
    xpd = 0.0
    pattern: ScatteringPatternKind = "lambertian"
    color_rgb: tuple[float, float, float] | None = None

    for child in elem:
        cname = child.get("name", "")
        cval = _substitute_defaults(child.get("value", ""), defaults)
        if child.tag == "string" and cname == "type":
            itu_type = cval
        elif child.tag == "string" and cname == "scattering_pattern":
            norm_pat = cval.strip().lower().replace("_", "-")
            if norm_pat in _SCATTERING_SET:
                pattern = parse(norm_pat, ScatteringPatternKind, "scattering_pattern")
            else:
                losses.record(
                    f"/bsdf/{mat_id}/scattering_pattern/{cval}",
                    f"Unknown scattering pattern {cval!r} defaulted to 'lambertian'.",
                    "unsupported",
                    False,
                )
        elif child.tag == "float" and cname in ("relative_permittivity", "permittivity"):
            rel_eps = _parse_float_tokens(cval, 1, f"{mat_id}.{cname}")[0]
        elif child.tag == "float" and cname == "conductivity":
            cond = _parse_float_tokens(cval, 1, f"{mat_id}.conductivity")[0]
        elif child.tag == "float" and cname == "thickness":
            thickness = _parse_float_tokens(cval, 1, f"{mat_id}.thickness")[0]
        elif child.tag == "float" and cname == "scattering_coefficient":
            scattering = _parse_float_tokens(cval, 1, f"{mat_id}.scattering_coefficient")[
                0
            ]
        elif child.tag == "float" and cname == "xpd_coefficient":
            xpd = _parse_float_tokens(cval, 1, f"{mat_id}.xpd_coefficient")[0]
        elif child.tag == "rgb" and cname in ("reflectance", "color", "base_color"):
            rgb = _parse_float_tokens(cval, 3, f"{mat_id}.{cname}")
            color_rgb = (rgb[0], rgb[1], rgb[2])
        else:
            losses.record(
                f"/bsdf/{mat_id}/{child.tag}[{cname}]",
                f"Unsupported Mitsuba BSDF child <{child.tag} name={cname!r}> was ignored.",
                "dropped",
                False,
            )

    return MitsubaRadioMaterial(
        mat_id,
        bsdf_kind=bsdf_kind,
        itu_type=itu_type,
        relative_permittivity=rel_eps,
        conductivity_s_m=cond,
        thickness_m=thickness,
        scattering_coefficient=scattering,
        xpd_coefficient=xpd,
        scattering_pattern=pattern,
        color_rgb=color_rgb,
    )


def _triangulate_native_mesh(
    mesh: NativeMeshData,
    owner: str,
    losses: _LossCollector,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 3:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Mesh {owner!r} must have 3D vertices.")
    tris: list[tuple[int, int, int]] = []
    had_ngon = False
    for block in mesh.cells:
        if block.cell_type == "triangle":
            for row in block.data:
                tris.append((int(row[0]), int(row[1]), int(row[2])))
        elif block.cell_type in ("quad", "polygon"):
            had_ngon = True
            if block.offsets is not None:
                start = 0
                for end_val in block.offsets:
                    stop = int(end_val)
                    poly = [int(v) for v in block.data[start:stop]]
                    start = stop
                    for k in range(1, len(poly) - 1):
                        tris.append((poly[0], poly[k], poly[k + 1]))
            else:
                for row in block.data:
                    poly = [int(v) for v in row]
                    for k in range(1, len(poly) - 1):
                        tris.append((poly[0], poly[k], poly[k + 1]))
    if had_ngon:
        losses.record(
            f"{owner}/polygons",
            "Polygonal faces with >3 vertices were fan-triangulated into triangles.",
            "transformed",
            False,
        )
    if not tris:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Mesh {owner!r} contains zero faces.")
    return points, np.asarray(tris, dtype=np.int32)


def _read_referenced_mesh(
    filename_raw: str,
    mesh_fmt: MitsubaMeshFormat,
    source_dir: Path | None,
    trusted_root: Path | None,
    limits: ResourceLimits,
    remaining_bytes: list[int],
    losses: _LossCollector,
    owner: str,
    /,
) -> tuple[np.ndarray, np.ndarray, str]:
    if trusted_root is None or source_dir is None:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External Mitsuba mesh {filename_raw!r} requires a filesystem trusted_root.",
        )
    cleaned = filename_raw.strip()
    if not cleaned or "://" in cleaned:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Unsupported or remote Mitsuba mesh path {filename_raw!r}.",
        )
    raw_path = Path(cleaned)
    if raw_path.is_absolute():
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Absolute Mitsuba mesh path {filename_raw!r} is refused.",
        )
    target = source_dir / raw_path
    if remaining_bytes[0] <= 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "Cumulative Mitsuba scene bytes exceed configured max_bytes.",
        )
    sub_limits = ResourceLimits(
        max_bytes=remaining_bytes[0],
        max_depth=limits.max_depth,
        max_nodes=limits.max_nodes,
        max_attributes=limits.max_attributes,
        max_losses=limits.max_losses,
    )
    try:
        mesh_res = read_bounded_resource(
            target, trusted_root=trusted_root, limits=sub_limits
        )
    except ResourceReadError as error:
        _resource_failure(error)
    remaining_bytes[0] -= len(mesh_res.data)
    try:
        native_mesh = (
            decode_ply_bytes(mesh_res.data)
            if mesh_fmt == "ply"
            else decode_obj_bytes(mesh_res.data)
        )
    except Exception as error:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Failed to decode {mesh_fmt.upper()} mesh {filename_raw!r}: {error}",
        )
    verts, tris = _triangulate_native_mesh(native_mesh, owner, losses)
    safe_name = _safe_relative_posix(cleaned, "filename")
    return verts, tris, safe_name


def _parse_shape_element(
    elem: ET.Element,
    index: int,
    defaults: Mapping[str, str],
    source_dir: Path | None,
    trusted_root: Path | None,
    limits: ResourceLimits,
    remaining_bytes: list[int],
    inline_materials: list[MitsubaRadioMaterial],
    losses: _LossCollector,
    /,
) -> MitsubaShapeEntry | None:
    shape_id = _substitute_defaults(elem.get("id", f"shape_{index}"), defaults)
    raw_type = _substitute_defaults(elem.get("type", ""), defaults).strip().lower()
    to_world = _parse_transform_element(
        elem.find("transform"), defaults, losses, f"/shape/{shape_id}"
    )

    filename_raw: str | None = None
    face_normals = True
    mat_ref = "itu_concrete"
    for child in elem:
        cname = child.get("name", "")
        cval = _substitute_defaults(child.get("value", ""), defaults)
        if child.tag == "string" and cname == "filename":
            filename_raw = cval
        elif child.tag == "boolean" and cname == "face_normals":
            face_normals = cval.strip().lower() in ("true", "1")
        elif child.tag == "ref":
            ref_id = _substitute_defaults(child.get("id", ""), defaults)
            if ref_id:
                mat_ref = ref_id
        elif child.tag == "bsdf":
            inline_mat = _parse_bsdf_element(child, defaults, losses, f"{shape_id}_bsdf")
            inline_materials.append(inline_mat)
            mat_ref = inline_mat.material_id
        elif child.tag == "transform":
            continue
        else:
            losses.record(
                f"/shape/{shape_id}/{child.tag}[{cname}]",
                f"Unsupported Mitsuba shape child <{child.tag} name={cname!r}> was ignored.",
                "dropped",
                False,
            )

    if raw_type in _MESH_FORMAT_SET:
        if filename_raw is None:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Mitsuba {raw_type!r} shape {shape_id!r} is missing a filename string.",
            )
        mesh_fmt = parse(raw_type, MitsubaMeshFormat, "shape type")
        verts, tris, safe_fname = _read_referenced_mesh(
            filename_raw,
            mesh_fmt,
            source_dir,
            trusted_root,
            limits,
            remaining_bytes,
            losses,
            f"/shape/{shape_id}",
        )
        return MitsubaShapeEntry(
            shape_id,
            mesh_fmt,
            verts,
            tris,
            material_ref=mat_ref,
            to_world=to_world,
            filename=safe_fname,
            face_normals=face_normals,
        )
    if raw_type == "rectangle":
        verts, tris = _canonical_rectangle_mesh()
        return MitsubaShapeEntry(
            shape_id,
            "rectangle",
            verts,
            tris,
            material_ref=mat_ref,
            to_world=to_world,
            face_normals=face_normals,
        )
    if raw_type == "cube":
        verts, tris = _canonical_cube_mesh()
        return MitsubaShapeEntry(
            shape_id,
            "cube",
            verts,
            tris,
            material_ref=mat_ref,
            to_world=to_world,
            face_normals=face_normals,
        )
    losses.record(
        f"/shape/{shape_id}/type/{raw_type}",
        f"Unsupported Mitsuba shape type {raw_type!r} was skipped.",
        "unsupported",
        True,
    )
    return None


def _parse_endpoint_element(
    elem: ET.Element,
    kind: MitsubaEndpointKind,
    index: int,
    defaults: Mapping[str, str],
    losses: _LossCollector,
    /,
) -> MitsubaEndpointMetadata:
    eid = _substitute_defaults(elem.get("id", f"{kind}_{index}"), defaults)
    ptype = _substitute_defaults(elem.get("type", "unknown"), defaults)
    to_world = _parse_transform_element(
        elem.find("transform"), defaults, losses, f"/{kind}/{eid}"
    )
    props: dict[str, str] = {}
    for child in elem:
        if child.tag == "transform":
            continue
        cname = child.get("name", child.tag)
        cval = _substitute_defaults(child.get("value", ""), defaults)
        if child.tag in (
            "string",
            "float",
            "integer",
            "boolean",
            "rgb",
            "point",
            "vector",
        ):
            props[f"{child.tag}:{cname}"] = cval
        elif child.tag == "film":
            props["film:type"] = _substitute_defaults(child.get("type", ""), defaults)
        elif child.tag == "sampler":
            props["sampler:type"] = _substitute_defaults(child.get("type", ""), defaults)
    return MitsubaEndpointMetadata(eid, kind, ptype, to_world=to_world, properties=props)


# ---------------------------------------------------------------------------
# Bounded resource admission and public read/write APIs.
# ---------------------------------------------------------------------------


def _resolve_limits(limits: ResourceLimits | None, /) -> ResourceLimits:
    if limits is None:
        return DEFAULT_MITSUBA_LIMITS
    if not isinstance(limits, ResourceLimits):
        raise TypeError("limits must be a ResourceLimits or None.")
    return limits


def _admit_xml_source(
    source: str | os.PathLike[str] | bytes,
    trusted_root: str | os.PathLike[str] | None,
    limits: ResourceLimits,
    /,
) -> tuple[BoundedResource, Path | None, Path | None]:
    if isinstance(source, bytes):
        try:
            return bounded_resource_from_bytes(source, limits=limits), None, None
        except ResourceReadError as error:
            _resource_failure(error)
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError("source must be a filesystem path or bytes.")
    file_path = Path(os.fspath(source))
    if trusted_root is None:
        root_path = file_path.parent
        target = Path(file_path.name) if ".." not in file_path.parts else file_path
    else:
        root_path = Path(os.fspath(trusted_root))
        target = relative_target_for_root(file_path, root_path)
    try:
        resource = read_bounded_resource(target, trusted_root=root_path, limits=limits)
    except ResourceReadError as error:
        _resource_failure(error)
    resolved_root = root_path.resolve()
    source_dir = (
        Path(resource.manifest.source_path).parent
        if resource.manifest.source_path is not None
        else resolved_root
    )
    return resource, resolved_root, source_dir


def read_mitsuba_scene(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    require_lossless: bool = False,
) -> tuple[MitsubaSceneDocument, AdapterReport]:
    """Read one bounded Mitsuba 3 XML scene and its referenced ``.ply``/``.obj`` meshes."""
    resolved_limits = _resolve_limits(limits)
    if not isinstance(require_lossless, bool):
        raise TypeError("require_lossless must be a bool.")
    resource, root_path, source_dir = _admit_xml_source(
        source, trusted_root, resolved_limits
    )
    try:
        decoded = decode_xml_resource(resource)
    except ResourceReadError as error:
        _resource_failure(error)
    root = decoded.root
    if root.tag != "scene":
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Mitsuba XML root element must be <scene>; got <{root.tag}>.",
        )

    version = root.get("version", "3.0.0").strip() or "3.0.0"
    defaults: dict[str, str] = {}
    materials: list[MitsubaRadioMaterial] = []
    shapes: list[MitsubaShapeEntry] = []
    emitters: list[MitsubaEndpointMetadata] = []
    sensors: list[MitsubaEndpointMetadata] = []
    losses = _LossCollector(resolved_limits.max_losses, [])
    remaining_bytes = [resolved_limits.max_bytes - len(resource.data)]

    for child in root:
        tag = child.tag
        if tag == "default":
            d_name = child.get("name", "").strip()
            d_val = child.get("value", "")
            if d_name:
                defaults[d_name] = d_val
        elif tag == "bsdf":
            materials.append(
                _parse_bsdf_element(child, defaults, losses, f"bsdf_{len(materials)}")
            )
        elif tag == "shape":
            parsed_shape = _parse_shape_element(
                child,
                len(shapes),
                defaults,
                source_dir,
                root_path,
                resolved_limits,
                remaining_bytes,
                materials,
                losses,
            )
            if parsed_shape is not None:
                shapes.append(parsed_shape)
        elif tag == "emitter":
            emitters.append(
                _parse_endpoint_element(child, "emitter", len(emitters), defaults, losses)
            )
        elif tag == "sensor":
            sensors.append(
                _parse_endpoint_element(child, "sensor", len(sensors), defaults, losses)
            )
        else:
            losses.record(
                f"/scene/{tag}",
                f"Top-level Mitsuba XML element <{tag}> is outside the RF scene subset.",
                "dropped",
                False,
            )

    try:
        accounted = account_bounded_resource(
            decoded.resource,
            depth=decoded.resource.manifest.observed_depth,
            nodes=decoded.resource.manifest.observed_nodes,
            attributes=decoded.resource.manifest.observed_attributes,
            losses=len(losses.items),
        )
    except ResourceReadError as error:
        _resource_failure(error)

    document = MitsubaSceneDocument(
        shapes,
        materials=materials,
        emitters=emitters,
        sensors=sensors,
        version=version,
        resource_manifest=accounted.manifest,
    )
    source_id = canonical_fingerprint(
        {
            "kind": "mitsuba-xml-source",
            "content_sha256": accounted.manifest.content_sha256,
            "size_bytes": accounted.manifest.size_bytes,
        }
    )
    status = AdapterStatus.DECLARED_LOSS if losses.items else AdapterStatus.LOSSLESS
    report = AdapterReport(
        status,
        "mitsuba-xml",
        "phydrax-mitsuba-scene-document",
        source_id=source_id,
        target_id=document.document_id,
        stage="import",
        source_profile=AdapterFormatProfile(
            "mitsuba-xml", qualifiers={"profile": "mitsuba-3-xml-rf", "version": version}
        ),
        target_profile=AdapterFormatProfile("phydrax-mitsuba-scene-document"),
        coordinate_mapping=("Mitsuba <transform name='to_world'> applied in meters",),
        preserved_fields=(
            "<bsdf> radio and ITU-R P.2040 materials",
            "<shape> PLY/OBJ/rectangle/cube geometry and transforms",
            "<emitter> and <sensor> endpoint metadata",
        ),
        assumptions=(
            "Host-only XXE-safe bounded XML decoding via decode_xml_resource",
            "External mesh files confined strictly beneath trusted_root",
        ),
        losses=losses.items,
        requirements=(AdapterRequirement(_CAP_MITSUBA_SCENE.semantic_id, required=True),),
        capabilities=(_CAP_MITSUBA_SCENE, _CAP_MITSUBA_RADIO_MAT, _CAP_MITSUBA_MESH),
    )
    if require_lossless and losses.items:
        raise MitsubaAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Lossless Mitsuba XML import requested, but unsupported elements were encountered.",
            report=report,
        )
    return document, report


def _fmt_matrix_str(mat: np.ndarray, /) -> str:
    return " ".join(f"{float(v):.17g}" for v in mat.reshape((-1,)))


def _append_transform_xml(parent: ET.Element, xform: MitsubaTransform, /) -> None:
    if xform.is_identity:
        return
    t_elem = ET.SubElement(parent, "transform", {"name": "to_world"})
    ET.SubElement(t_elem, "matrix", {"value": _fmt_matrix_str(xform.matrix)})


def _append_material_xml(root: ET.Element, mat: MitsubaRadioMaterial, /) -> None:
    bsdf = ET.SubElement(root, "bsdf", {"type": mat.bsdf_kind, "id": mat.material_id})
    if mat.itu_type is not None:
        ET.SubElement(bsdf, "string", {"name": "type", "value": mat.itu_type})
    if mat.relative_permittivity is not None:
        ET.SubElement(
            bsdf,
            "float",
            {
                "name": "relative_permittivity",
                "value": f"{mat.relative_permittivity:.17g}",
            },
        )
    if mat.conductivity_s_m is not None:
        ET.SubElement(
            bsdf,
            "float",
            {"name": "conductivity", "value": f"{mat.conductivity_s_m:.17g}"},
        )
    ET.SubElement(
        bsdf, "float", {"name": "thickness", "value": f"{mat.thickness_m:.17g}"}
    )
    ET.SubElement(
        bsdf,
        "float",
        {
            "name": "scattering_coefficient",
            "value": f"{mat.scattering_coefficient:.17g}",
        },
    )
    ET.SubElement(
        bsdf,
        "float",
        {"name": "xpd_coefficient", "value": f"{mat.xpd_coefficient:.17g}"},
    )
    ET.SubElement(
        bsdf,
        "string",
        {"name": "scattering_pattern", "value": mat.scattering_pattern},
    )
    if mat.color_rgb is not None:
        r, g, b = mat.color_rgb
        ET.SubElement(
            bsdf, "rgb", {"name": "reflectance", "value": f"{r:.17g}, {g:.17g}, {b:.17g}"}
        )


def _append_endpoint_xml(root: ET.Element, ep: MitsubaEndpointMetadata, /) -> None:
    elem = ET.SubElement(root, ep.kind, {"type": ep.plugin_type, "id": ep.endpoint_id})
    _append_transform_xml(elem, ep.to_world)
    for key, val in ep.properties:
        if ":" in key:
            tag_name, prop_name = key.split(":", 1)
            if tag_name in (
                "string",
                "float",
                "integer",
                "boolean",
                "rgb",
                "point",
                "vector",
            ):
                ET.SubElement(elem, tag_name, {"name": prop_name, "value": val})


@checked
def write_mitsuba_scene(
    document: MitsubaSceneDocument,
    destination: str | os.PathLike[str],
    /,
    *,
    mesh_format: MitsubaMeshFormat = "ply",
    mesh_subdir: str = "meshes",
    binary_ply: bool = False,
    mode: PublicationMode = "exclusive",
    limits: ResourceLimits | None = None,
) -> tuple[PublicationReceipt, AdapterReport]:
    """Publish immutable mesh assets, then atomically commit the scene XML."""
    resolved_limits = _resolve_limits(limits)
    mfmt = parse(mesh_format, MitsubaMeshFormat, "mesh_format")
    pub_mode = parse(mode, PublicationMode, "mode")
    if not isinstance(binary_ply, bool):
        raise TypeError("binary_ply must be a bool.")
    safe_subdir = _safe_relative_posix(mesh_subdir, "mesh_subdir")

    xml_path = Path(os.fspath(destination))
    if pub_mode == "exclusive" and os.path.lexists(xml_path):
        raise FileExistsError(xml_path)
    scene_dir = xml_path.parent
    root = ET.Element("scene", {"version": document.version})

    for mat in document.materials:
        _append_material_xml(root, mat)

    assets: dict[str, tuple[str, bytes]] = {}
    referenced_bytes = 0
    for shape in document.shapes:
        if shape.shape_kind in ("rectangle", "cube"):
            vertices, triangles = (
                _canonical_rectangle_mesh()
                if shape.shape_kind == "rectangle"
                else _canonical_cube_mesh()
            )
            if not np.array_equal(vertices, shape.vertices) or not np.array_equal(
                triangles, shape.triangles
            ):
                _fail(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    f"Mitsuba analytic shape {shape.shape_id!r} does not use its canonical mesh.",
                )
            s_elem = ET.SubElement(
                root, "shape", {"type": shape.shape_kind, "id": shape.shape_id}
            )
            ET.SubElement(
                s_elem,
                "boolean",
                {
                    "name": "face_normals",
                    "value": "true" if shape.face_normals else "false",
                },
            )
            _append_transform_xml(s_elem, shape.to_world)
            ET.SubElement(s_elem, "ref", {"name": "bsdf", "id": shape.material_ref})
            continue

        native_mesh = NativeMeshData(
            points=shape.vertices,
            cells=(NativeCellBlock("triangle", shape.triangles.astype(np.int64)),),
        )
        mesh_bytes = (
            encode_ply_bytes(native_mesh, binary=binary_ply)
            if mfmt == "ply"
            else encode_obj_bytes(native_mesh)
        )
        digest = hashlib.sha256(mesh_bytes).hexdigest()
        rel_file = f"{safe_subdir}/{digest}.{mfmt}"
        assets.setdefault(rel_file, (digest, mesh_bytes))
        referenced_bytes += len(mesh_bytes)
        if referenced_bytes > resolved_limits.max_bytes:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Serialized Mitsuba mesh payloads exceed max_bytes={resolved_limits.max_bytes}.",
            )
        s_elem = ET.SubElement(root, "shape", {"type": mfmt, "id": shape.shape_id})
        ET.SubElement(s_elem, "string", {"name": "filename", "value": rel_file})
        ET.SubElement(
            s_elem,
            "boolean",
            {"name": "face_normals", "value": "true" if shape.face_normals else "false"},
        )
        _append_transform_xml(s_elem, shape.to_world)
        ET.SubElement(s_elem, "ref", {"name": "bsdf", "id": shape.material_ref})

    for ep in document.emitters:
        _append_endpoint_xml(root, ep)
    for ep in document.sensors:
        _append_endpoint_xml(root, ep)

    ET.indent(root, space="    ")
    xml_bytes = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + ET.tostring(root, encoding="unicode")
        + "\n"
    ).encode("utf-8")
    if referenced_bytes + len(xml_bytes) > resolved_limits.max_bytes:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Serialized Mitsuba XML scene exceeds max_bytes={resolved_limits.max_bytes}.",
        )
    # Never rewrite a file an earlier scene generation may still reference.
    for rel_file, (digest, payload) in assets.items():
        try:
            publish_bytes(
                scene_dir / rel_file, payload, maximum_bytes=resolved_limits.max_bytes
            )
        except FileExistsError:
            try:
                existing = read_bounded_resource(
                    rel_file, trusted_root=scene_dir, limits=resolved_limits
                )
            except ResourceReadError as error:
                _resource_failure(error)
            if existing.manifest.content_sha256 != digest:
                _fail(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    f"Existing Mitsuba mesh asset {rel_file!r} disagrees with its content address.",
                )
    receipt = publish_bytes(
        xml_path, xml_bytes, maximum_bytes=resolved_limits.max_bytes, mode=pub_mode
    )
    target_id = canonical_fingerprint(
        {
            "kind": "mitsuba-xml-output",
            "mesh_format": mfmt,
            "content_sha256": hashlib.sha256(xml_bytes).hexdigest(),
            "size_bytes": len(xml_bytes),
        }
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "phydrax-mitsuba-scene-document",
        "mitsuba-xml",
        source_id=document.document_id,
        target_id=target_id,
        stage="export",
        source_profile=AdapterFormatProfile("phydrax-mitsuba-scene-document"),
        target_profile=AdapterFormatProfile(
            "mitsuba-xml",
            qualifiers={"profile": "mitsuba-3-xml-rf", "mesh_format": mfmt},
        ),
        coordinate_mapping=("Mitsuba <transform name='to_world'> preserved in meters",),
        preserved_fields=(
            "<bsdf> radio and ITU-R P.2040 materials",
            "<shape> PLY/OBJ/rectangle/cube geometry and transforms",
            "<emitter> and <sensor> endpoint metadata",
        ),
        assumptions=(
            "Immutable, content-addressed mesh assets are published before the XML commit",
        ),
        requirements=(AdapterRequirement(_CAP_MITSUBA_SCENE.semantic_id, required=True),),
        capabilities=(_CAP_MITSUBA_SCENE, _CAP_MITSUBA_RADIO_MAT, _CAP_MITSUBA_MESH),
    )
    return receipt, report


__all__ = [
    "DEFAULT_MITSUBA_LIMITS",
    "MitsubaAdapterError",
    "MitsubaBSDFKind",
    "MitsubaEndpointKind",
    "MitsubaEndpointMetadata",
    "MitsubaMeshFormat",
    "MitsubaRadioMaterial",
    "MitsubaSceneDocument",
    "MitsubaShapeEntry",
    "MitsubaShapeKind",
    "MitsubaTransform",
    "MitsubaTriangleDim",
    "MitsubaVertexDim",
    "read_mitsuba_scene",
    "write_mitsuba_scene",
]
