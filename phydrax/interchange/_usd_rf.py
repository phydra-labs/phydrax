#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded-security OpenUSD RF propagation scene interchange adapter.

Reuses :mod:`phydrax.interchange._usd_common` for both:

* **Tier 1 (zero-dependency `.usda`)**: bounded ASCII lexer, recursive-descent
  stage parser, external layer confinement, and canonical `.usda` emitter.
* **Tier 2 (optional binary `.usdc` / `.usd` via `pxr.Usd`)**: capability-gated
  loading with external-arc stripping prior to ``Stage.Open``.

Captures ``UsdGeom.Mesh`` geometry and transforms, ``primvars:MaterialTag``,
``primvars:SurfaceTag``, ``primvars:GlobalSurfaceHash``, ``AerialRF*`` flags,
``PointInstancer`` vegetation canopies (``vegetation:MaterialHash``), and
georeference metadata (``asim:crs``, ``asim:center_lat``, ``asim:center_lon``,
``asim:vertical_datum``, ``metersPerUnit``, ``upAxis``), lowering directly into
:class:`phydrax.electromagnetics.propagation.PropagationScene`.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, assert_never, final, get_args, Literal, Never, TypeAliasType

import equinox as eqx
import numpy as np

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
    CanopyVegetationMaterial,
    ITUMaterialName,
    RFMaterialSpec,
)
from ..electromagnetics.propagation._scene import (
    build_propagation_scene,
    PropagationScene,
    TransceiverPlacement,
)
from ..geometry._surface_hash import (
    encode_octahedral_morton_hash,
    encode_surface_class_hash,
    SpatialSurfaceHashConfig,
    SurfaceHashClass,
)
from ..geometry._wedges import WedgeExtractionPolicy
from ..typing import (
    as_host_array,
    checked,
    ConvertibleToArray,
    Dim,
    HostFloat64,
    HostInt32,
    HostUInt64,
    parse,
    Scope,
    Size,
)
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
from ._usd_common import (
    all_stage_asset_refs,
    compose_external_stage,
    compute_max_prim_depth,
    detect_usd_format_kind,
    ensure_emit_node,
    export_pxr_binary_stage,
    fmt_usda_float,
    fmt_usda_int_list,
    fmt_usda_str_list,
    fmt_usda_string,
    fmt_usda_tuple,
    fmt_usda_vec_list,
    parse_pxr_binary_stage,
    parse_usda_text,
    relative_target_for_root,
    render_usda_stage,
    require_pxr_modules,
    UsdAssetRef,
    UsdEmitNode,
    UsdFormatKind,
    UsdPrimAst,
    UsdStageAst,
)


type UsdRFFormatKind = UsdFormatKind
type UsdRFUpAxis = Literal["X", "Y", "Z"]

DEFAULT_USD_RF_LIMITS: ResourceLimits = ResourceLimits(
    max_bytes=64 * 1024 * 1024,
    max_depth=64,
    max_nodes=200_000,
    max_attributes=500_000,
    max_losses=4_096,
)

_CAP_USD_RF_SCENE = AdapterCapability("openusd-rf.scene")
_CAP_USD_RF_VEGETATION = AdapterCapability("openusd-rf.vegetation-instancer")
_CAP_USD_RF_GEOREF = AdapterCapability("openusd-rf.georeference")
_CAP_ID_UNKNOWN = AdapterCapability("openusd-rf.unsupported-attribute").capability_id

_IDENTITY_QUAT: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
_ZERO_VEC3: tuple[float, float, float] = (0.0, 0.0, 0.0)
_ONE_VEC3: tuple[float, float, float] = (1.0, 1.0, 1.0)
_UINT64_MAX: int = (1 << 64) - 1
_RAD_PER_DEG: float = math.pi / 180.0

_KNOWN_PRIM_TYPES: frozenset[str] = frozenset(
    ("", "Xform", "Scope", "Mesh", "PointInstancer", "Material", "GeomSubset")
)
_KNOWN_XFORM_ATTRS: frozenset[str] = frozenset(
    (
        "xformOpOrder",
        "xformOp:translate",
        "xformOp:orient",
        "xformOp:rotateXYZ",
        "xformOp:rotateZYX",
        "xformOp:rotateX",
        "xformOp:rotateY",
        "xformOp:rotateZ",
        "xformOp:scale",
        "xformOp:transform",
    )
)
_KNOWN_MESH_ATTRS: frozenset[str] = _KNOWN_XFORM_ATTRS | frozenset(
    (
        "points",
        "faceVertexCounts",
        "faceVertexIndices",
        "normals",
        "extent",
        "doubleSided",
        "orientation",
        "subdivisionScheme",
        "primvars:MaterialTag",
        "primvars:SurfaceTag",
        "primvars:GlobalSurfaceHash",
        "AerialRFMesh",
        "AerialRFDiffuse",
        "AerialRFDiffraction",
        "AerialRFTransmission",
        "AerialRFdS",
    )
)
_KNOWN_INSTANCER_ATTRS: frozenset[str] = _KNOWN_XFORM_ATTRS | frozenset(
    (
        "positions",
        "orientations",
        "scales",
        "protoIndices",
        "extent",
        "vegetation:MaterialHash",
        "vegetation:MaterialTag",
        "vegetation:CanopyRadius",
        "primvars:MaterialTag",
    )
)
_KNOWN_GEOREF_ATTRS: frozenset[str] = frozenset(
    ("asim:crs", "asim:center_lat", "asim:center_lon", "asim:vertical_datum")
)
_KNOWN_STAGE_META_KEYS: frozenset[str] = (
    frozenset(
        (
            "defaultPrim",
            "metersPerUnit",
            "upAxis",
            "doc",
            "subLayers",
            "customLayerData",
            "startTimeCode",
            "endTimeCode",
            "framesPerSecond",
            "timeCodesPerSecond",
        )
    )
    | _KNOWN_GEOREF_ATTRS
)


def _literal_values(alias: object, /) -> frozenset[str]:
    target = alias.__value__ if isinstance(alias, TypeAliasType) else alias
    return frozenset(str(item) for item in get_args(target))


_ITU_MATERIAL_SET: frozenset[str] = _literal_values(ITUMaterialName)


class UsdRFVertexDim(Dim, minimum=3):
    """Vertex count of one OpenUSD RF mesh prim."""


class UsdRFTriangleDim(Dim, minimum=1):
    """Triangle face count of one OpenUSD RF mesh prim."""


class UsdRFVegetationDim(Dim, minimum=1):
    """Instance count of one OpenUSD RF PointInstancer vegetation canopy."""


class UsdRFAdapterError(AdapterError):
    """Fail-closed OpenUSD RF scene interchange error retaining its report."""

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
    raise UsdRFAdapterError(status, message)


def _resource_failure(error: ResourceReadError, /) -> Never:
    status = (
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        if error.reason == "policy"
        else AdapterStatus.INCONSISTENT_SOURCE
        if error.reason == "inconsistent"
        else AdapterStatus.MALFORMED_SOURCE
    )
    raise UsdRFAdapterError(status, str(error)) from error


def _finite_float(value: object, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _positive_finite_float(value: object, name: str, /) -> float:
    scalar = _finite_float(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be strictly positive.")
    return scalar


def _nonempty_str(value: str, name: str, /) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be non-empty.")
    return text


def _optional_str(value: str | None, name: str, /) -> str | None:
    if value is None:
        return None
    return _nonempty_str(value, name)


def _validate_prim_path(path: str, name: str, /) -> str:
    cleaned = _nonempty_str(path, name)
    if not cleaned.startswith("/"):
        raise ValueError(f"{name} must be an absolute USD prim path starting with '/'.")
    parts = [part for part in PurePosixPath(cleaned).parts if part != "/"]
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(f"Invalid USD prim path {path!r}.")
    return "/" + "/".join(parts)


def _validate_uint64_optional(value: int | None, name: str, /) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer or None.")
    ival = int(value)
    if ival < 0 or ival > _UINT64_MAX:
        raise ValueError(f"{name} must lie in [0, 2^64 - 1]; got {ival}.")
    return ival


def _vec3_tuple(value: ConvertibleToArray, name: str, /) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector.")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _quat_tuple(
    value: ConvertibleToArray, name: str, /
) -> tuple[float, float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite unit quaternion (w, x, y, z).")
    norm = float(np.linalg.norm(arr))
    if not norm > 0.0 or abs(norm - 1.0) > 1.0e-3:
        raise ValueError(f"{name} must be a unit quaternion.")
    unit = arr / norm
    if unit[0] < 0.0:
        unit = -unit
    return (float(unit[0]), float(unit[1]), float(unit[2]), float(unit[3]))


def _quat_to_rot(quat: Sequence[float] | np.ndarray, /) -> np.ndarray:
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _rot_to_quat(rot: np.ndarray, /) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = 2.0 * math.sqrt(1.0 + trace)
        q = np.asarray(
            (
                0.25 * s,
                (rot[2, 1] - rot[1, 2]) / s,
                (rot[0, 2] - rot[2, 0]) / s,
                (rot[1, 0] - rot[0, 1]) / s,
            ),
            dtype=np.float64,
        )
    else:
        diag = int(np.argmax(np.diag(rot)))
        if diag == 0:
            s = 2.0 * math.sqrt(1.0 + float(rot[0, 0] - rot[1, 1] - rot[2, 2]))
            q = np.asarray(
                (
                    (rot[2, 1] - rot[1, 2]) / s,
                    0.25 * s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                ),
                dtype=np.float64,
            )
        elif diag == 1:
            s = 2.0 * math.sqrt(1.0 + float(rot[1, 1] - rot[0, 0] - rot[2, 2]))
            q = np.asarray(
                (
                    (rot[0, 2] - rot[2, 0]) / s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    0.25 * s,
                    (rot[1, 2] + rot[2, 1]) / s,
                ),
                dtype=np.float64,
            )
        else:
            s = 2.0 * math.sqrt(1.0 + float(rot[2, 2] - rot[0, 0] - rot[1, 1]))
            q = np.asarray(
                (
                    (rot[1, 0] - rot[0, 1]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                    (rot[1, 2] + rot[2, 1]) / s,
                    0.25 * s,
                ),
                dtype=np.float64,
            )
    q = q / float(np.linalg.norm(q))
    return -q if q[0] < 0.0 else q


def _rot_axis_deg(axis: int, deg: float, /) -> np.ndarray:
    rad = deg * _RAD_PER_DEG
    c, s = math.cos(rad), math.sin(rad)
    if axis == 0:
        return np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)
    if axis == 1:
        return np.asarray(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
    return np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Immutable OpenUSD RF scene data models.
# ---------------------------------------------------------------------------


@final
class UsdRFGeoreference(StrictModule, NonTrainableState):
    """Georeferencing metadata carried on an OpenUSD RF stage."""

    crs: str | None = eqx.field(static=True)
    center_lat_deg: float | None = eqx.field(static=True)
    center_lon_deg: float | None = eqx.field(static=True)
    vertical_datum: str | None = eqx.field(static=True)
    georeference_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        crs: str | None = None,
        center_lat_deg: float | None = None,
        center_lon_deg: float | None = None,
        vertical_datum: str | None = None,
    ) -> None:
        crs_ = _optional_str(crs, "crs")
        vdatum_ = _optional_str(vertical_datum, "vertical_datum")
        lat_: float | None = None
        lon_: float | None = None
        if center_lat_deg is not None:
            lat_ = _finite_float(center_lat_deg, "center_lat_deg")
            if lat_ < -90.0 or lat_ > 90.0:
                raise ValueError("center_lat_deg must lie in [-90, 90].")
        if center_lon_deg is not None:
            lon_ = _finite_float(center_lon_deg, "center_lon_deg")
            if lon_ < -180.0 or lon_ > 180.0:
                raise ValueError("center_lon_deg must lie in [-180, 180].")
        self.crs = crs_
        self.center_lat_deg = lat_
        self.center_lon_deg = lon_
        self.vertical_datum = vdatum_
        self.georeference_id = canonical_fingerprint(
            {
                "kind": "usd-rf-georeference",
                "crs": crs_,
                "center_lat_deg": lat_,
                "center_lon_deg": lon_,
                "vertical_datum": vdatum_,
            }
        )

    @property
    def is_populated(self) -> bool:
        return (
            self.crs is not None
            or self.center_lat_deg is not None
            or self.center_lon_deg is not None
            or self.vertical_datum is not None
        )


@final
class UsdRFMeshPrim(StrictModule, NonTrainableState):
    """One ``UsdGeom.Mesh`` prim with RF propagation primvars and AerialRF flags."""

    __strict_contract__ = True

    vertices: HostFloat64[UsdRFVertexDim, Literal[3]]
    triangles: HostInt32[UsdRFTriangleDim, Literal[3]]
    face_surface_hashes: HostUInt64[UsdRFTriangleDim] | None
    path: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    translation: tuple[float, float, float] = eqx.field(static=True)
    orientation_wxyz: tuple[float, float, float, float] = eqx.field(static=True)
    scale: tuple[float, float, float] = eqx.field(static=True)
    material_tag: str = eqx.field(static=True)
    face_material_tags: tuple[str, ...] = eqx.field(static=True)
    surface_tag: str | None = eqx.field(static=True)
    global_surface_hash: int | None = eqx.field(static=True)
    rf_mesh: bool = eqx.field(static=True)
    rf_diffuse: bool = eqx.field(static=True)
    rf_diffraction: bool = eqx.field(static=True)
    rf_transmission: bool = eqx.field(static=True)
    rf_ds: float | None = eqx.field(static=True)
    vertex_count: Size[UsdRFVertexDim] = eqx.field(static=True)
    triangle_count: Size[UsdRFTriangleDim] = eqx.field(static=True)
    prim_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        vertices: ConvertibleToArray,
        triangles: ConvertibleToArray,
        /,
        *,
        name: str | None = None,
        translation: ConvertibleToArray = _ZERO_VEC3,
        orientation_wxyz: ConvertibleToArray = _IDENTITY_QUAT,
        scale: ConvertibleToArray = _ONE_VEC3,
        material_tag: str = "concrete",
        face_material_tags: Sequence[str] = (),
        surface_tag: str | None = None,
        global_surface_hash: int | None = None,
        face_surface_hashes: ConvertibleToArray | None = None,
        rf_mesh: bool = True,
        rf_diffuse: bool = False,
        rf_diffraction: bool = True,
        rf_transmission: bool = False,
        rf_ds: float | None = None,
    ) -> None:
        clean_path = _validate_prim_path(path, "path")
        prim_name = (
            PurePosixPath(clean_path).name
            if name is None
            else _nonempty_str(name, "name")
        )
        scope = Scope()
        verts = as_host_array(
            np.array(vertices, dtype=np.float64, copy=True),
            HostFloat64[UsdRFVertexDim, Literal[3]],
            "vertices",
            scope=scope,
        )
        if not np.all(np.isfinite(verts)):
            raise ValueError("UsdRFMeshPrim vertices must be finite.")
        raw_tris = np.asarray(triangles)
        if np.issubdtype(raw_tris.dtype, np.bool_) or not np.issubdtype(
            raw_tris.dtype, np.integer
        ):
            raise TypeError("triangles must be an integer array.")
        if np.any(raw_tris < 0) or np.any(raw_tris >= min(verts.shape[0], 2**31)):
            raise ValueError("triangles contains out-of-range vertex indices.")
        tris = as_host_array(
            np.array(raw_tris, dtype=np.int32, copy=True),
            HostInt32[UsdRFTriangleDim, Literal[3]],
            "triangles",
            scope=scope,
        )
        verts.setflags(write=False)
        tris.setflags(write=False)

        face_hashes: np.ndarray | None = None
        if face_surface_hashes is not None:
            raw_h = np.asarray(face_surface_hashes)
            if np.issubdtype(raw_h.dtype, np.bool_) or not np.issubdtype(
                raw_h.dtype, np.integer
            ):
                raise TypeError("face_surface_hashes must be an integer array.")
            if np.any(raw_h < 0):
                raise ValueError("face_surface_hashes entries must be non-negative.")
            face_hashes = as_host_array(
                np.array(raw_h, dtype=np.uint64, copy=True),
                HostUInt64[UsdRFTriangleDim],
                "face_surface_hashes",
                scope=scope,
            )
            face_hashes.setflags(write=False)

        mat_tag = _nonempty_str(material_tag, "material_tag")
        face_tags = tuple(
            _nonempty_str(t, "face_material_tags") for t in face_material_tags
        )
        if face_tags and len(face_tags) != tris.shape[0]:
            raise ValueError(
                f"face_material_tags length ({len(face_tags)}) must match "
                f"triangle_count ({tris.shape[0]})."
            )
        surf_tag = _optional_str(surface_tag, "surface_tag")
        g_hash = _validate_uint64_optional(global_surface_hash, "global_surface_hash")
        for flag_val, flag_name in (
            (rf_mesh, "rf_mesh"),
            (rf_diffuse, "rf_diffuse"),
            (rf_diffraction, "rf_diffraction"),
            (rf_transmission, "rf_transmission"),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"{flag_name} must be a bool.")
        ds_val: float | None = None
        if rf_ds is not None:
            ds_val = _finite_float(rf_ds, "rf_ds")
            if ds_val < 0.0:
                raise ValueError("rf_ds must be nonnegative.")

        t_vec = _vec3_tuple(translation, "translation")
        q_vec = _quat_tuple(orientation_wxyz, "orientation_wxyz")
        s_vec = _vec3_tuple(scale, "scale")
        if any(abs(c) <= 0.0 for c in s_vec):
            raise ValueError("scale components must be nonzero.")

        self.vertices = verts
        self.triangles = tris
        self.face_surface_hashes = face_hashes
        self.path = clean_path
        self.name = prim_name
        self.translation = t_vec
        self.orientation_wxyz = q_vec
        self.scale = s_vec
        self.material_tag = mat_tag
        self.face_material_tags = face_tags
        self.surface_tag = surf_tag
        self.global_surface_hash = g_hash
        self.rf_mesh = rf_mesh
        self.rf_diffuse = rf_diffuse
        self.rf_diffraction = rf_diffraction
        self.rf_transmission = rf_transmission
        self.rf_ds = ds_val
        self.vertex_count = verts.shape[0]
        self.triangle_count = tris.shape[0]
        self.prim_id = canonical_fingerprint(
            {
                "kind": "usd-rf-mesh-prim",
                "path": clean_path,
                "name": prim_name,
                "vertices": array_bytes_digest(verts),
                "triangles": array_bytes_digest(tris),
                "translation": list(t_vec),
                "orientation_wxyz": list(q_vec),
                "scale": list(s_vec),
                "material_tag": mat_tag,
                "face_material_tags": list(face_tags),
                "surface_tag": surf_tag,
                "global_surface_hash": g_hash,
                "face_surface_hashes": (
                    None if face_hashes is None else array_bytes_digest(face_hashes)
                ),
                "rf_flags": [
                    rf_mesh,
                    rf_diffuse,
                    rf_diffraction,
                    rf_transmission,
                    ds_val,
                ],
            }
        )

    def world_vertices(self) -> np.ndarray:
        """Return ``(vertex_count, 3)`` vertices transformed into world meters."""
        scaled = self.vertices * np.asarray(self.scale, dtype=np.float64)[None, :]
        rot = _quat_to_rot(self.orientation_wxyz)
        trans = np.asarray(self.translation, dtype=np.float64)
        return (scaled @ rot.T) + trans[None, :]


@final
class UsdRFVegetationInstance(StrictModule, NonTrainableState):
    """One ``UsdGeom.PointInstancer`` vegetation canopy group."""

    __strict_contract__ = True

    positions: HostFloat64[UsdRFVegetationDim, Literal[3]]
    scales: HostFloat64[UsdRFVegetationDim, Literal[3]]
    orientations_wxyz: HostFloat64[UsdRFVegetationDim, Literal[4]]
    proto_indices: HostInt32[UsdRFVegetationDim]
    path: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    material_hash: int | None = eqx.field(static=True)
    material_tag: str = eqx.field(static=True)
    canopy_radius_m: float = eqx.field(static=True)
    instance_count: Size[UsdRFVegetationDim] = eqx.field(static=True)
    instance_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        positions: ConvertibleToArray,
        /,
        *,
        name: str | None = None,
        scales: ConvertibleToArray | None = None,
        orientations_wxyz: ConvertibleToArray | None = None,
        proto_indices: ConvertibleToArray | None = None,
        material_hash: int | None = None,
        material_tag: str = "canopy-vegetation",
        canopy_radius_m: float = 2.0,
    ) -> None:
        clean_path = _validate_prim_path(path, "path")
        prim_name = (
            PurePosixPath(clean_path).name
            if name is None
            else _nonempty_str(name, "name")
        )
        scope = Scope()
        pos = as_host_array(
            np.array(positions, dtype=np.float64, copy=True),
            HostFloat64[UsdRFVegetationDim, Literal[3]],
            "positions",
            scope=scope,
        )
        if not np.all(np.isfinite(pos)):
            raise ValueError("Vegetation positions must be finite.")
        count = pos.shape[0]
        if scales is None:
            sc = np.ones((count, 3), dtype=np.float64)
        else:
            sc = as_host_array(
                np.array(scales, dtype=np.float64, copy=True),
                HostFloat64[UsdRFVegetationDim, Literal[3]],
                "scales",
                scope=scope,
            )
            if not np.all(np.isfinite(sc)) or np.any(sc <= 0.0):
                raise ValueError(
                    "Vegetation scales must be finite and strictly positive."
                )
        if orientations_wxyz is None:
            ori = np.zeros((count, 4), dtype=np.float64)
            ori[:, 0] = 1.0
        else:
            ori = as_host_array(
                np.array(orientations_wxyz, dtype=np.float64, copy=True),
                HostFloat64[UsdRFVegetationDim, Literal[4]],
                "orientations_wxyz",
                scope=scope,
            )
            norms = np.linalg.norm(ori, axis=1, keepdims=True)
            if not np.all(np.isfinite(ori)) or np.any(norms <= 0.0):
                raise ValueError(
                    "Vegetation orientations must be finite nonzero quaternions."
                )
            ori = ori / norms
        if proto_indices is None:
            pidx = np.zeros((count,), dtype=np.int32)
        else:
            raw_p = np.asarray(proto_indices)
            if np.issubdtype(raw_p.dtype, np.bool_) or not np.issubdtype(
                raw_p.dtype, np.integer
            ):
                raise TypeError("proto_indices must be an integer array.")
            pidx = as_host_array(
                np.array(raw_p, dtype=np.int32, copy=True),
                HostInt32[UsdRFVegetationDim],
                "proto_indices",
                scope=scope,
            )
            if np.any(pidx < 0):
                raise ValueError("proto_indices must be non-negative.")

        pos.setflags(write=False)
        sc.setflags(write=False)
        ori.setflags(write=False)
        pidx.setflags(write=False)
        m_hash = _validate_uint64_optional(material_hash, "material_hash")
        m_tag = _nonempty_str(material_tag, "material_tag")
        radius = _positive_finite_float(canopy_radius_m, "canopy_radius_m")

        self.positions = pos
        self.scales = sc
        self.orientations_wxyz = ori
        self.proto_indices = pidx
        self.path = clean_path
        self.name = prim_name
        self.material_hash = m_hash
        self.material_tag = m_tag
        self.canopy_radius_m = radius
        self.instance_count = count
        self.instance_id = canonical_fingerprint(
            {
                "kind": "usd-rf-vegetation-instance",
                "path": clean_path,
                "name": prim_name,
                "positions": array_bytes_digest(pos),
                "scales": array_bytes_digest(sc),
                "orientations_wxyz": array_bytes_digest(ori),
                "proto_indices": array_bytes_digest(pidx),
                "material_hash": m_hash,
                "material_tag": m_tag,
                "canopy_radius_m": radius,
            }
        )


def _normalize_itu_tag(tag: str, /) -> str:
    cleaned = tag.strip().lower().replace("-", "_")
    for prefix in ("mat_itu_", "itu_", "rf_"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def _resolve_rf_material(
    tag: str,
    overrides: Mapping[str, RFMaterialSpec] | None,
    default_material: ITUMaterialName,
    rf_diffuse: bool,
    rf_ds: float | None,
    /,
) -> RFMaterialSpec:
    if overrides is not None:
        if tag in overrides:
            return overrides[tag]
        norm = _normalize_itu_tag(tag)
        if norm in overrides:
            return overrides[norm]
    norm = _normalize_itu_tag(tag)
    scatter = (
        float(min(max(rf_ds, 0.0), 1.0))
        if (rf_diffuse and rf_ds is not None)
        else (0.2 if rf_diffuse else 0.0)
    )
    if norm == "pec":
        return RFMaterialSpec(
            is_pec=True,
            scattering_coefficient=scatter,
            name=tag,
            provenance="openusd-rf-pec",
        )
    if norm in _ITU_MATERIAL_SET:
        itu_name = parse(norm, ITUMaterialName, "material_tag")
        return builtin_itu_rf_material(itu_name, scattering_coefficient=scatter)
    fallback = builtin_itu_rf_material(default_material, scattering_coefficient=scatter)
    return RFMaterialSpec(
        permittivity_a=fallback.permittivity_a,
        permittivity_b=fallback.permittivity_b,
        conductivity_c=fallback.conductivity_c,
        conductivity_d=fallback.conductivity_d,
        thickness_m=fallback.thickness_m,
        scattering_coefficient=scatter,
        xpd_coefficient=fallback.xpd_coefficient,
        roughness_rms_m=fallback.roughness_rms_m,
        name=tag,
        provenance=f"openusd-rf-default:{default_material}",
    )


def _octahedron_shell(
    center: np.ndarray, scale: np.ndarray, orientation_wxyz: np.ndarray, radius: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented 8-triangle octahedron proxy canopy shell."""
    unit_verts = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    rot = _quat_to_rot(orientation_wxyz)
    verts = (unit_verts * (radius * scale)[None, :]) @ rot.T + center[None, :]
    tris = np.asarray(
        (
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ),
        dtype=np.int32,
    )
    return verts, tris


def _centroid_surface_hashes(
    vertices: np.ndarray,
    triangles: np.ndarray,
    georef: UsdRFGeoreference,
    hash_config: SpatialSurfaceHashConfig,
    /,
) -> np.ndarray:
    centroids = np.mean(vertices[triangles], axis=1)
    if georef.center_lat_deg is not None and georef.center_lon_deg is not None:
        lat0 = math.radians(georef.center_lat_deg)
        lon0 = math.radians(georef.center_lon_deg)
        earth_r = 6_371_008.8
        cos_lat = max(math.cos(lat0), 1.0e-6)
        lat = lat0 + centroids[:, 1] / earth_r
        lon = lon0 + centroids[:, 0] / (earth_r * cos_lat)
        return np.asarray(
            encode_octahedral_morton_hash(lat, lon, config=hash_config), dtype=np.uint64
        )
    origin = np.mean(centroids, axis=0, keepdims=True)
    rel = centroids - origin
    norms = np.linalg.norm(rel, axis=1, keepdims=True)
    unit = rel / np.where(norms > 1.0e-12, norms, 1.0)
    lat = np.arcsin(np.clip(unit[:, 2], -1.0, 1.0))
    lon = np.arctan2(unit[:, 1], unit[:, 0])
    return np.asarray(
        encode_octahedral_morton_hash(lat, lon, config=hash_config), dtype=np.uint64
    )


def _append_mesh_for_scene(
    mesh: UsdRFMeshPrim,
    obj_idx: int,
    vertex_offset: int,
    georef: UsdRFGeoreference,
    hash_config: SpatialSurfaceHashConfig,
    material_overrides: Mapping[str, RFMaterialSpec] | None,
    default_material: ITUMaterialName,
    material_registry: dict[tuple[str, bool, float | None], int],
    materials_list: list[RFMaterialSpec],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    world_v = mesh.world_vertices()
    tris = mesh.triangles + np.int32(vertex_offset)
    n_tris = tris.shape[0]
    if mesh.face_material_tags:
        mat_ids = np.empty((n_tris,), dtype=np.int32)
        for f_idx, tag in enumerate(mesh.face_material_tags):
            key = (tag, mesh.rf_diffuse, mesh.rf_ds)
            slot = material_registry.get(key)
            if slot is None:
                slot = len(materials_list)
                material_registry[key] = slot
                materials_list.append(
                    _resolve_rf_material(
                        tag,
                        material_overrides,
                        default_material,
                        mesh.rf_diffuse,
                        mesh.rf_ds,
                    )
                )
            mat_ids[f_idx] = slot
    else:
        key = (mesh.material_tag, mesh.rf_diffuse, mesh.rf_ds)
        slot = material_registry.get(key)
        if slot is None:
            slot = len(materials_list)
            material_registry[key] = slot
            materials_list.append(
                _resolve_rf_material(
                    mesh.material_tag,
                    material_overrides,
                    default_material,
                    mesh.rf_diffuse,
                    mesh.rf_ds,
                )
            )
        mat_ids = np.full((n_tris,), slot, dtype=np.int32)

    if mesh.face_surface_hashes is not None:
        hashes = mesh.face_surface_hashes.copy()
    elif mesh.global_surface_hash is not None:
        hashes = np.full((n_tris,), mesh.global_surface_hash, dtype=np.uint64)
    else:
        hashes = _centroid_surface_hashes(world_v, mesh.triangles, georef, hash_config)
    obj_ids = np.full((n_tris,), obj_idx, dtype=np.int32)
    canopy_ids = np.full((n_tris,), -1, dtype=np.int32)
    return world_v, tris, mat_ids, obj_ids, hashes, canopy_ids


def _append_vegetation_for_scene(
    veg: UsdRFVegetationInstance,
    canopy_idx: int,
    obj_idx: int,
    vertex_offset: int,
    hash_config: SpatialSurfaceHashConfig,
    material_slot: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts_parts: list[np.ndarray] = []
    tris_parts: list[np.ndarray] = []
    v_off = vertex_offset
    for idx in range(veg.instance_count):
        v_inst, t_inst = _octahedron_shell(
            veg.positions[idx],
            veg.scales[idx],
            veg.orientations_wxyz[idx],
            veg.canopy_radius_m,
        )
        verts_parts.append(v_inst)
        tris_parts.append(t_inst + np.int32(v_off))
        v_off += v_inst.shape[0]
    all_v = np.vstack(verts_parts)
    all_t = np.vstack(tris_parts)
    n_tris = all_t.shape[0]
    veg_hash = (
        veg.material_hash
        if veg.material_hash is not None
        else int(
            encode_surface_class_hash(SurfaceHashClass.VEGETATION, config=hash_config)
        )
    )
    mat_ids = np.full((n_tris,), material_slot, dtype=np.int32)
    obj_ids = np.full((n_tris,), obj_idx, dtype=np.int32)
    hashes = np.full((n_tris,), veg_hash, dtype=np.uint64)
    canopy_ids = np.full((n_tris,), canopy_idx, dtype=np.int32)
    return all_v, all_t, mat_ids, obj_ids, hashes, canopy_ids


@final
class UsdRFSceneDocument(StrictModule, NonTrainableState):
    """Canonical host-only OpenUSD RF scene document."""

    default_prim: str = eqx.field(static=True)
    meters_per_unit: float = eqx.field(static=True)
    up_axis: UsdRFUpAxis = eqx.field(static=True)
    georeference: UsdRFGeoreference = eqx.field(static=True)
    meshes: tuple[UsdRFMeshPrim, ...]
    vegetation: tuple[UsdRFVegetationInstance, ...]
    resource_manifest: ResourceManifest | None = eqx.field(static=True)
    document_id: str = eqx.field(static=True)

    def __init__(
        self,
        meshes: Sequence[UsdRFMeshPrim],
        /,
        *,
        vegetation: Sequence[UsdRFVegetationInstance] = (),
        default_prim: str = "World",
        meters_per_unit: float = 1.0,
        up_axis: UsdRFUpAxis = "Z",
        georeference: UsdRFGeoreference | None = None,
        resource_manifest: ResourceManifest | None = None,
    ) -> None:
        mesh_tuple = tuple(meshes)
        if not all(isinstance(m, UsdRFMeshPrim) for m in mesh_tuple):
            raise TypeError("meshes must contain UsdRFMeshPrim values.")
        veg_tuple = tuple(vegetation)
        if not all(isinstance(v, UsdRFVegetationInstance) for v in veg_tuple):
            raise TypeError("vegetation must contain UsdRFVegetationInstance values.")
        if georeference is not None and not isinstance(georeference, UsdRFGeoreference):
            raise TypeError("georeference must be a UsdRFGeoreference or None.")
        if resource_manifest is not None and not isinstance(
            resource_manifest, ResourceManifest
        ):
            raise TypeError("resource_manifest must be a ResourceManifest or None.")
        mesh_paths = [m.path for m in mesh_tuple]
        if len(set(mesh_paths)) != len(mesh_paths):
            raise ValueError("UsdRFSceneDocument mesh prim paths must be unique.")
        veg_paths = [v.path for v in veg_tuple]
        if len(set(veg_paths)) != len(veg_paths):
            raise ValueError("UsdRFSceneDocument vegetation prim paths must be unique.")
        default_p = _nonempty_str(default_prim, "default_prim")
        mpu = _positive_finite_float(meters_per_unit, "meters_per_unit")
        axis = parse(up_axis, UsdRFUpAxis, "up_axis")
        georef = UsdRFGeoreference() if georeference is None else georeference

        sorted_meshes = tuple(sorted(mesh_tuple, key=lambda item: item.path))
        sorted_veg = tuple(sorted(veg_tuple, key=lambda item: item.path))
        self.default_prim = default_p
        self.meters_per_unit = mpu
        self.up_axis = axis
        self.georeference = georef
        self.meshes = sorted_meshes
        self.vegetation = sorted_veg
        self.resource_manifest = resource_manifest
        self.document_id = canonical_fingerprint(
            {
                "kind": "usd-rf-scene-document",
                "default_prim": default_p,
                "meters_per_unit": mpu,
                "up_axis": axis,
                "georeference": georef.georeference_id,
                "meshes": [m.prim_id for m in sorted_meshes],
                "vegetation": [v.instance_id for v in sorted_veg],
            }
        )

    def to_propagation_scene(
        self,
        tx_placements: Sequence[TransceiverPlacement] = (),
        rx_placements: Sequence[TransceiverPlacement] = (),
        /,
        *,
        material_overrides: Mapping[str, RFMaterialSpec] | None = None,
        canopy_overrides: Mapping[str, CanopyVegetationMaterial] | None = None,
        default_material: ITUMaterialName = "concrete",
        wedge_policy: WedgeExtractionPolicy | None = None,
        include_vegetation_canopies: bool = True,
        coordinate_contract: SpatialCoordinateContract | None = None,
        hash_config: SpatialSurfaceHashConfig | None = None,
    ) -> PropagationScene:
        """Lower this OpenUSD RF document into a differentiable ``PropagationScene``."""
        def_mat = parse(default_material, ITUMaterialName, "default_material")
        if not isinstance(include_vegetation_canopies, bool):
            raise TypeError("include_vegetation_canopies must be a bool.")
        if wedge_policy is not None and not isinstance(
            wedge_policy, WedgeExtractionPolicy
        ):
            raise TypeError("wedge_policy must be a WedgeExtractionPolicy or None.")
        if hash_config is not None and not isinstance(
            hash_config, SpatialSurfaceHashConfig
        ):
            raise TypeError("hash_config must be a SpatialSurfaceHashConfig or None.")
        cfg = SpatialSurfaceHashConfig() if hash_config is None else hash_config

        active_meshes = [m for m in self.meshes if m.rf_mesh]
        if not active_meshes:
            raise ValueError(
                "UsdRFSceneDocument contains no active AerialRFMesh primitives to lower."
            )

        verts_list: list[np.ndarray] = []
        tris_list: list[np.ndarray] = []
        mat_id_list: list[np.ndarray] = []
        obj_id_list: list[np.ndarray] = []
        hash_list: list[np.ndarray] = []
        canopy_face_list: list[np.ndarray] = []
        materials_list: list[RFMaterialSpec] = []
        material_registry: dict[tuple[str, bool, float | None], int] = {}
        diffraction_flags: list[bool] = []
        v_offset = 0

        for obj_idx, mesh in enumerate(active_meshes):
            v_arr, t_arr, m_arr, o_arr, h_arr, c_arr = _append_mesh_for_scene(
                mesh,
                obj_idx,
                v_offset,
                self.georeference,
                cfg,
                material_overrides,
                def_mat,
                material_registry,
                materials_list,
            )
            verts_list.append(v_arr)
            tris_list.append(t_arr)
            mat_id_list.append(m_arr)
            obj_id_list.append(o_arr)
            hash_list.append(h_arr)
            canopy_face_list.append(c_arr)
            diffraction_flags.append(mesh.rf_diffraction)
            v_offset += v_arr.shape[0]

        canopies_list: list[CanopyVegetationMaterial] = []
        if include_vegetation_canopies and self.vegetation:
            veg_mat_key = ("canopy-vegetation-surface", False, None)
            veg_mat_slot = material_registry.get(veg_mat_key)
            if veg_mat_slot is None:
                veg_mat_slot = len(materials_list)
                material_registry[veg_mat_key] = veg_mat_slot
                materials_list.append(
                    builtin_itu_rf_material("wood", scattering_coefficient=0.15)
                )
            for veg in self.vegetation:
                canopy_idx = len(canopies_list)
                canopy = (
                    canopy_overrides[veg.material_tag]
                    if canopy_overrides is not None
                    and veg.material_tag in canopy_overrides
                    else CanopyVegetationMaterial(name=veg.material_tag)
                )
                canopies_list.append(canopy)
                obj_idx = len(diffraction_flags)
                v_arr, t_arr, m_arr, o_arr, h_arr, c_arr = _append_vegetation_for_scene(
                    veg, canopy_idx, obj_idx, v_offset, cfg, veg_mat_slot
                )
                verts_list.append(v_arr)
                tris_list.append(t_arr)
                mat_id_list.append(m_arr)
                obj_id_list.append(o_arr)
                hash_list.append(h_arr)
                canopy_face_list.append(c_arr)
                diffraction_flags.append(False)
                v_offset += v_arr.shape[0]

        resolved_wedge_policy = wedge_policy
        if resolved_wedge_policy is None and not all(diffraction_flags):
            resolved_wedge_policy = WedgeExtractionPolicy(
                object_diffraction_mask=tuple(diffraction_flags)
            )

        return build_propagation_scene(
            np.vstack(verts_list),
            np.vstack(tris_list),
            tuple(materials_list),
            np.concatenate(mat_id_list),
            face_object_ids=np.concatenate(obj_id_list),
            face_surface_hashes=np.concatenate(hash_list),
            wedge_policy=resolved_wedge_policy,
            canopies=tuple(canopies_list),
            canopy_face_ids=np.concatenate(canopy_face_list),
            transmitters=tx_placements,
            receivers=rx_placements,
            coordinate_contract=coordinate_contract,
            hash_config=cfg,
        )


# ---------------------------------------------------------------------------
# Bounded resource admission, external layer resolution, and AST extraction.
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
        _tag: str = "",
    ) -> None:
        if len(self.items) >= self.max_losses:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD RF loss count exceeds configured max_losses={self.max_losses}.",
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


def _resolve_limits(limits: ResourceLimits | None, /) -> ResourceLimits:
    if limits is None:
        return DEFAULT_USD_RF_LIMITS
    if not isinstance(limits, ResourceLimits):
        raise TypeError("limits must be a ResourceLimits or None.")
    return limits


def _admit_source(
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


def _resolve_external_asset_path(
    ref: UsdAssetRef,
    source_dir: Path | None,
    trusted_root: Path | None,
    allow_external_layers: bool,
    /,
) -> Path:
    if not allow_external_layers:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External USD {ref.kind} asset {ref.asset_path!r} is disabled by policy.",
        )
    if trusted_root is None or source_dir is None:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External USD {ref.kind} asset {ref.asset_path!r} cannot be resolved "
            "without a filesystem trusted_root.",
        )
    raw = ref.asset_path.strip()
    if not raw or "://" in raw:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Unsupported or remote USD asset URI {ref.asset_path!r}.",
        )
    candidate = Path(raw)
    if candidate.is_absolute():
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Absolute external USD asset path {ref.asset_path!r} is refused.",
        )
    return source_dir / candidate


def _parse_stage_from_bytes(
    data: bytes,
    fmt: UsdRFFormatKind,
    limits: ResourceLimits,
    losses: _LossCollector,
    allow_external_layers: bool,
    trusted_root: Path | None,
    source_dir: Path | None,
    /,
) -> UsdStageAst:
    match fmt:
        case "usda":
            try:
                text = data.decode("utf-8", errors="strict")
            except UnicodeDecodeError as error:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"USDA source is not valid UTF-8: {error}",
                )
            return parse_usda_text(text, limits, on_loss=losses.record, fail=_fail)
        case "usdc" | "usd":
            return parse_pxr_binary_stage(
                data,
                fmt,
                limits,
                lambda ref: _resolve_external_asset_path(
                    ref, source_dir, trusted_root, allow_external_layers
                ),
                lambda cap: require_pxr_modules(cap, fail=_fail),
                fail=_fail,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _compose_external_layers(
    stage: UsdStageAst,
    source_dir: Path | None,
    trusted_root: Path | None,
    limits: ResourceLimits,
    losses: _LossCollector,
    allow_external_layers: bool,
    remaining_bytes: list[int],
    active_keys: set[tuple[int | None, int | None, str]],
    depth_left: int,
    /,
) -> None:
    refs = all_stage_asset_refs(stage)
    if not refs:
        return
    if depth_left <= 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "USD external layer composition exceeds configured max_depth.",
        )
    for ref in refs:
        target = _resolve_external_asset_path(
            ref, source_dir, trusted_root, allow_external_layers
        )
        if remaining_bytes[0] <= 0 or trusted_root is None:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                "Cumulative USD layer bytes exceed configured max_bytes.",
            )
        sub_limits = ResourceLimits(
            max_bytes=remaining_bytes[0],
            max_depth=limits.max_depth,
            max_nodes=limits.max_nodes,
            max_attributes=limits.max_attributes,
            max_losses=limits.max_losses,
        )
        try:
            sub_res = read_bounded_resource(
                target, trusted_root=trusted_root, limits=sub_limits
            )
        except ResourceReadError as error:
            _resource_failure(error)
        remaining_bytes[0] -= len(sub_res.data)
        key = (
            sub_res.manifest.file_device,
            sub_res.manifest.file_inode,
            sub_res.manifest.content_sha256,
        )
        if key in active_keys:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Cyclic external USD layer reference detected at {ref.asset_path!r}.",
            )
        sub_fmt = detect_usd_format_kind(
            sub_res.data, sub_res.manifest.source_path, None, fail=_fail
        )
        sub_dir = (
            Path(sub_res.manifest.source_path).parent
            if sub_res.manifest.source_path is not None
            else trusted_root
        )
        sub_stage = _parse_stage_from_bytes(
            sub_res.data,
            sub_fmt,
            limits,
            losses,
            allow_external_layers,
            trusted_root,
            sub_dir,
        )
        active_keys.add(key)
        try:
            _compose_external_layers(
                sub_stage,
                sub_dir,
                trusted_root,
                limits,
                losses,
                allow_external_layers,
                remaining_bytes,
                active_keys,
                depth_left - 1,
            )
        finally:
            active_keys.discard(key)
        compose_external_stage(stage, sub_stage, ref, fail=_fail)
    stage.max_depth = max(stage.max_depth, compute_max_prim_depth(stage.root_prims))


def _coerce_bool(val: Any, default: bool, /) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return bool(int(val))
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    _fail(AdapterStatus.MALFORMED_SOURCE, f"Invalid boolean USD attribute value {val!r}.")


def _coerce_float(val: Any, name: str, /) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Expected numeric USD value for {name}.")
    out = float(val)
    if not math.isfinite(out):
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Non-finite USD numeric value for {name}.")
    return out


def _coerce_vec3(val: Any, name: str, /) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Expected 3-tuple for USD {name}.")
    return np.asarray([_coerce_float(c, name) for c in val], dtype=np.float64)


def _coerce_quat(val: Any, name: str, /) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Expected 4-tuple quaternion for {name}.")
    q = np.asarray([_coerce_float(c, name) for c in val], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Zero quaternion for USD {name}.")
    q = q / n
    return -q if q[0] < 0.0 else q


def _xform_op_matrix(op: str, value: Any, /) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    _, kind, *_ = op.split(":")
    match kind:
        case "translate":
            mat[:3, 3] = _coerce_vec3(value, op)
        case "orient":
            mat[:3, :3] = _quat_to_rot(_coerce_quat(value, op))
        case "scale":
            mat[:3, :3] = np.diag(_coerce_vec3(value, op))
        case "rotateX" | "rotateY" | "rotateZ":
            mat[:3, :3] = _rot_axis_deg("XYZ".index(kind[-1]), _coerce_float(value, op))
        case (
            "rotateXYZ"
            | "rotateXZY"
            | "rotateYXZ"
            | "rotateYZX"
            | "rotateZXY"
            | "rotateZYX"
        ):
            angles = _coerce_vec3(value, op)
            for axis_name in kind[6:]:
                axis = "XYZ".index(axis_name)
                mat[:3, :3] = _rot_axis_deg(axis, float(angles[axis])) @ mat[:3, :3]
        case "transform":
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 4
                or any(
                    not isinstance(row, (list, tuple)) or len(row) != 4 for row in value
                )
            ):
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    "xformOp:transform must be a 4x4 matrix.",
                )
            mat = np.asarray(
                [[_coerce_float(component, op) for component in row] for row in value],
                dtype=np.float64,
            ).T
            if not np.array_equal(mat[3], (0.0, 0.0, 0.0, 1.0)):
                _fail(
                    AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                    "USD projective transforms are unsupported.",
                )
        case _:
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"Unsupported USD transform operation {op!r}.",
            )
    return mat


def _local_xform(prim: UsdPrimAst, /) -> tuple[np.ndarray, bool]:
    order_entry = prim.attributes.get("xformOpOrder")
    mat = np.eye(4, dtype=np.float64)
    if order_entry is None:
        return mat, False
    order = order_entry[1]
    if not isinstance(order, (list, tuple)) or any(
        not isinstance(op, str) for op in order
    ):
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Invalid xformOpOrder on {prim.path!r}.")
    reset = False
    for entry in order:
        if entry == "!resetXformStack!":
            mat = np.eye(4, dtype=np.float64)
            reset = True
            continue
        inverse = entry.startswith("!invert!")
        op = entry.removeprefix("!invert!")
        if not op.startswith("xformOp:") or op not in prim.attributes:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Missing USD transform operation {op!r} on {prim.path!r}.",
            )
        step = _xform_op_matrix(op, prim.attributes[op][1])
        if inverse:
            try:
                mat = np.linalg.solve(step.T, mat.T).T
            except np.linalg.LinAlgError:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Singular inverse USD transform operation {op!r}.",
                )
        else:
            mat = mat @ step
    return mat, reset


def _decompose_xform(linear: np.ndarray, path: str, /) -> tuple[np.ndarray, np.ndarray]:
    scale = np.linalg.norm(linear, axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0.0):
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Non-finite or singular USD transform on {path!r}.",
        )
    rot = linear / scale
    if not np.allclose(rot.T @ rot, np.eye(3), rtol=0.0, atol=1.0e-12):
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"USD shear on {path!r} cannot be represented as rotation and scale.",
        )
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] = -rot[:, 0]
        scale[0] = -scale[0]
    return _rot_to_quat(rot), scale


def _triangulate_faces(
    counts: Sequence[int],
    indices: Sequence[int],
    prim_path: str,
    vertex_count: int,
    losses: _LossCollector,
    /,
) -> tuple[np.ndarray, list[int]]:
    """Fan-triangulate USD faceVertexCounts/faceVertexIndices, returning (tris, face_map)."""
    tris: list[tuple[int, int, int]] = []
    face_map: list[int] = []
    cursor = 0
    had_ngon = False
    total_idx = len(indices)
    for f_idx, raw_cnt in enumerate(counts):
        cnt = raw_cnt
        if type(cnt) is not int or cnt < 3 or cursor + cnt > total_idx:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Invalid faceVertexCounts entry {cnt} on mesh {prim_path!r}.",
            )
        poly = list(indices[cursor : cursor + cnt])
        if any(
            type(index) is not int or not 0 <= index < min(vertex_count, 2**31)
            for index in poly
        ):
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Invalid face vertex index on {prim_path!r}.",
            )
        cursor += cnt
        if cnt > 3:
            had_ngon = True
        for k in range(1, cnt - 1):
            tris.append((poly[0], poly[k], poly[k + 1]))
            face_map.append(f_idx)
    if cursor != total_idx:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"faceVertexIndices length ({total_idx}) disagrees with sum(faceVertexCounts) "
            f"({cursor}) on mesh {prim_path!r}.",
        )
    if had_ngon:
        losses.record(
            f"{prim_path}.faceVertexCounts",
            "Polygonal faces with >3 vertices were fan-triangulated into triangles.",
            "transformed",
            False,
        )
    if not tris:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Mesh prim {prim_path!r} has zero faces.")
    return np.asarray(tris, dtype=np.int32), face_map


def _extract_georeference(
    stage: UsdStageAst, losses: _LossCollector, /
) -> UsdRFGeoreference:
    raw_custom = stage.metadata.get("customLayerData")
    custom_dict: Mapping[str, Any] = raw_custom if isinstance(raw_custom, Mapping) else {}
    root_attrs: dict[str, Any] = {}
    if stage.root_prims:
        default_name = stage.metadata.get("defaultPrim")
        root = next(
            (p for p in stage.root_prims if p.name == default_name),
            stage.root_prims[0],
        )
        root_attrs = {k: v[1] for k, v in root.attributes.items()}

    def lookup(key: str, /) -> Any:
        if key in custom_dict:
            return custom_dict[key]
        if key in stage.metadata:
            return stage.metadata[key]
        if key in root_attrs:
            return root_attrs[key]
        return None

    for key in stage.metadata:
        if key not in _KNOWN_STAGE_META_KEYS:
            losses.record(
                f"/{key}",
                f"Unknown USD stage metadata key {key!r} was ignored.",
                "dropped",
                False,
            )
    for key in custom_dict:
        if key not in _KNOWN_GEOREF_ATTRS:
            losses.record(
                f"/customLayerData/{key}",
                f"Unknown customLayerData entry {key!r} was ignored.",
                "dropped",
                False,
            )

    crs_raw = lookup("asim:crs")
    lat_raw = lookup("asim:center_lat")
    lon_raw = lookup("asim:center_lon")
    vd_raw = lookup("asim:vertical_datum")
    return UsdRFGeoreference(
        crs=None if crs_raw is None else str(crs_raw),
        center_lat_deg=None
        if lat_raw is None
        else _coerce_float(lat_raw, "asim:center_lat"),
        center_lon_deg=None
        if lon_raw is None
        else _coerce_float(lon_raw, "asim:center_lon"),
        vertical_datum=None if vd_raw is None else str(vd_raw),
    )


def _extract_mesh_prim(
    prim: UsdPrimAst,
    world_transform: np.ndarray,
    scale_m: float,
    losses: _LossCollector,
    /,
) -> UsdRFMeshPrim:
    for attr_name in sorted(prim.attributes):
        if attr_name not in _KNOWN_MESH_ATTRS and not attr_name.startswith("xformOp:"):
            losses.record(
                f"{prim.path}.{attr_name}",
                f"Unsupported USD Mesh attribute {attr_name!r} was ignored.",
                "dropped",
                False,
            )
    pts_entry = prim.attributes.get("points")
    cnt_entry = prim.attributes.get("faceVertexCounts")
    idx_entry = prim.attributes.get("faceVertexIndices")
    if pts_entry is None or cnt_entry is None or idx_entry is None:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Mesh prim {prim.path!r} must define points, faceVertexCounts, and faceVertexIndices.",
        )
    if not isinstance(pts_entry[1], (list, tuple)):
        _fail(
            AdapterStatus.MALFORMED_SOURCE, f"Mesh {prim.path!r} points must be a list."
        )
    verts = (
        np.asarray(
            [_coerce_vec3(p, f"{prim.path}.points") for p in pts_entry[1]],
            dtype=np.float64,
        )
        * scale_m
    )
    if not isinstance(cnt_entry[1], (list, tuple)) or not isinstance(
        idx_entry[1], (list, tuple)
    ):
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Mesh {prim.path!r} face topology must be integer arrays.",
        )
    tris, face_map = _triangulate_faces(
        cnt_entry[1], idx_entry[1], prim.path, verts.shape[0], losses
    )

    mat_tag = "concrete"
    face_tags: list[str] = []
    mat_entry = prim.attributes.get("primvars:MaterialTag")
    if mat_entry is not None and mat_entry[1] is not None:
        raw_mat = mat_entry[1]
        if isinstance(raw_mat, str):
            mat_tag = raw_mat
        elif isinstance(raw_mat, (list, tuple)) and len(raw_mat) == len(cnt_entry[1]):
            face_tags = [str(raw_mat[src_f]) for src_f in face_map]
            mat_tag = face_tags[0]
        elif isinstance(raw_mat, (list, tuple)) and len(raw_mat) == 1:
            mat_tag = str(raw_mat[0])
        else:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"primvars:MaterialTag on {prim.path!r} has invalid shape.",
            )

    surf_entry = prim.attributes.get("primvars:SurfaceTag")
    surf_tag = (
        None if (surf_entry is None or surf_entry[1] is None) else str(surf_entry[1])
    )

    global_hash: int | None = None
    face_hashes: np.ndarray | None = None
    hash_entry = prim.attributes.get("primvars:GlobalSurfaceHash")
    if hash_entry is not None and hash_entry[1] is not None:
        raw_h = hash_entry[1]
        if isinstance(raw_h, (int, np.integer)) and not isinstance(raw_h, bool):
            global_hash = int(raw_h)
        elif isinstance(raw_h, (list, tuple)) and len(raw_h) == len(cnt_entry[1]):
            face_hashes = np.asarray(
                [int(raw_h[src_f]) for src_f in face_map], dtype=np.uint64
            )
        elif isinstance(raw_h, (list, tuple)) and len(raw_h) == 1:
            global_hash = int(raw_h[0])
        else:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"primvars:GlobalSurfaceHash on {prim.path!r} has invalid shape.",
            )

    rf_mesh = _coerce_bool(
        None
        if "AerialRFMesh" not in prim.attributes
        else prim.attributes["AerialRFMesh"][1],
        True,
    )
    rf_diffuse = _coerce_bool(
        None
        if "AerialRFDiffuse" not in prim.attributes
        else prim.attributes["AerialRFDiffuse"][1],
        False,
    )
    rf_diff = _coerce_bool(
        None
        if "AerialRFDiffraction" not in prim.attributes
        else prim.attributes["AerialRFDiffraction"][1],
        True,
    )
    rf_trans = _coerce_bool(
        None
        if "AerialRFTransmission" not in prim.attributes
        else prim.attributes["AerialRFTransmission"][1],
        False,
    )
    ds_entry = prim.attributes.get("AerialRFdS")
    rf_ds = (
        None
        if (ds_entry is None or ds_entry[1] is None)
        else _coerce_float(ds_entry[1], f"{prim.path}.AerialRFdS")
    )

    quat, world_s = _decompose_xform(world_transform[:3, :3], prim.path)
    world_t = world_transform[:3, 3]
    return UsdRFMeshPrim(
        prim.path,
        verts,
        tris,
        name=prim.name,
        translation=(float(world_t[0]), float(world_t[1]), float(world_t[2])),
        orientation_wxyz=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
        scale=(float(world_s[0]), float(world_s[1]), float(world_s[2])),
        material_tag=mat_tag,
        face_material_tags=face_tags,
        surface_tag=surf_tag,
        global_surface_hash=global_hash,
        face_surface_hashes=face_hashes,
        rf_mesh=rf_mesh,
        rf_diffuse=rf_diffuse,
        rf_diffraction=rf_diff,
        rf_transmission=rf_trans,
        rf_ds=rf_ds,
    )


def _extract_vegetation_prim(
    prim: UsdPrimAst,
    world_transform: np.ndarray,
    scale_m: float,
    losses: _LossCollector,
    /,
) -> UsdRFVegetationInstance:
    for attr_name in sorted(prim.attributes):
        if attr_name not in _KNOWN_INSTANCER_ATTRS and not attr_name.startswith(
            "xformOp:"
        ):
            losses.record(
                f"{prim.path}.{attr_name}",
                f"Unsupported USD PointInstancer attribute {attr_name!r} was ignored.",
                "dropped",
                False,
            )
    pos_entry = prim.attributes.get("positions")
    if (
        pos_entry is None
        or not isinstance(pos_entry[1], (list, tuple))
        or not pos_entry[1]
    ):
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"PointInstancer {prim.path!r} must define non-empty positions.",
        )
    local_pos = (
        np.asarray(
            [_coerce_vec3(p, f"{prim.path}.positions") for p in pos_entry[1]],
            dtype=np.float64,
        )
        * scale_m
    )
    world_linear = world_transform[:3, :3]
    world_pos = local_pos @ world_linear.T + world_transform[:3, 3]
    count = world_pos.shape[0]

    sc_entry = prim.attributes.get("scales")
    if sc_entry is not None and isinstance(sc_entry[1], (list, tuple)):
        scales = np.asarray(
            [_coerce_vec3(s, f"{prim.path}.scales") for s in sc_entry[1]],
            dtype=np.float64,
        )
    else:
        scales = np.ones((count, 3), dtype=np.float64)

    ori_entry = prim.attributes.get("orientations")
    if ori_entry is not None and isinstance(ori_entry[1], (list, tuple)):
        orientations = np.asarray(
            [_coerce_quat(q, f"{prim.path}.orientations") for q in ori_entry[1]],
            dtype=np.float64,
        )
    else:
        orientations = None
    if not np.array_equal(world_linear, np.eye(3)):
        if scales.shape != (count, 3) or (
            orientations is not None and orientations.shape != (count, 4)
        ):
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"PointInstancer {prim.path!r} has inconsistent transform arrays.",
            )
        local_orientations = orientations
        orientations = np.empty((count, 4), dtype=np.float64)
        for index in range(count):
            linear = world_linear
            if local_orientations is not None:
                linear = linear @ _quat_to_rot(local_orientations[index])
            orientations[index], scales[index] = _decompose_xform(
                linear * scales[index], prim.path
            )

    pidx_entry = prim.attributes.get("protoIndices")
    if pidx_entry is not None and isinstance(pidx_entry[1], (list, tuple)):
        proto_indices = np.asarray([int(v) for v in pidx_entry[1]], dtype=np.int32)
    else:
        proto_indices = None

    mhash_entry = prim.attributes.get("vegetation:MaterialHash")
    material_hash = (
        None if (mhash_entry is None or mhash_entry[1] is None) else int(mhash_entry[1])
    )
    mtag_entry = prim.attributes.get("vegetation:MaterialTag") or prim.attributes.get(
        "primvars:MaterialTag"
    )
    material_tag = (
        "canopy-vegetation"
        if (mtag_entry is None or mtag_entry[1] is None)
        else str(mtag_entry[1])
    )
    rad_entry = prim.attributes.get("vegetation:CanopyRadius")
    radius = (
        2.0
        if (rad_entry is None or rad_entry[1] is None)
        else _coerce_float(rad_entry[1], f"{prim.path}.vegetation:CanopyRadius") * scale_m
    )
    return UsdRFVegetationInstance(
        prim.path,
        world_pos,
        name=prim.name,
        scales=scales,
        orientations_wxyz=orientations,
        proto_indices=proto_indices,
        material_hash=material_hash,
        material_tag=material_tag,
        canopy_radius_m=radius,
    )


def _walk_prims_to_rf(
    prims: Sequence[UsdPrimAst],
    parent_transform: np.ndarray,
    scale_m: float,
    meshes: list[UsdRFMeshPrim],
    vegetation: list[UsdRFVegetationInstance],
    losses: _LossCollector,
    is_root: bool,
    /,
) -> None:
    for prim in prims:
        if prim.specifier == "class":
            continue
        if prim.type_name not in _KNOWN_PRIM_TYPES:
            losses.record(
                f"{prim.path}/type/{prim.type_name}",
                f"USD prim type {prim.type_name!r} is outside the OpenUSD RF subset.",
                "unsupported",
                True,
            )
        local, reset = _local_xform(prim)
        local[:3, 3] *= scale_m
        world = local if reset else parent_transform @ local
        if prim.type_name == "Mesh":
            meshes.append(_extract_mesh_prim(prim, world, scale_m, losses))
        elif prim.type_name == "PointInstancer":
            vegetation.append(_extract_vegetation_prim(prim, world, scale_m, losses))
        else:
            allowed = _KNOWN_XFORM_ATTRS | (
                _KNOWN_GEOREF_ATTRS if is_root else frozenset()
            )
            for attr_name in sorted(prim.attributes):
                if attr_name not in allowed and not attr_name.startswith("xformOp:"):
                    losses.record(
                        f"{prim.path}.{attr_name}",
                        f"Unsupported attribute {attr_name!r} on {prim.type_name or 'prim'} was ignored.",
                        "dropped",
                        False,
                    )
        _walk_prims_to_rf(
            prim.children, world, scale_m, meshes, vegetation, losses, False
        )


# ---------------------------------------------------------------------------
# Canonical .usda serializer and public read/write APIs.
# ---------------------------------------------------------------------------


def _emit_xform_lines(
    node: UsdEmitNode,
    pos: tuple[float, float, float],
    ori: tuple[float, float, float, float],
    scale: tuple[float, float, float],
    inv_scale: float,
    /,
) -> None:
    # Every scene-document transform is already in world coordinates.
    order = ["!resetXformStack!"]
    if pos != _ZERO_VEC3:
        scaled_pos = tuple(v * inv_scale for v in pos)
        node.lines.append(f"double3 xformOp:translate = {fmt_usda_tuple(scaled_pos)}")
        order.append("xformOp:translate")
    if ori != _IDENTITY_QUAT:
        node.lines.append(f"quatf xformOp:orient = {fmt_usda_tuple(ori)}")
        order.append("xformOp:orient")
    if scale != _ONE_VEC3:
        node.lines.append(f"float3 xformOp:scale = {fmt_usda_tuple(scale)}")
        order.append("xformOp:scale")
    node.lines.append(f"uniform token[] xformOpOrder = {fmt_usda_str_list(order)}")


def _format_georef_stage_metadata(georef: UsdRFGeoreference, /) -> tuple[str, ...]:
    if not georef.is_populated:
        return ()
    entries: list[str] = []
    if georef.crs is not None:
        entries.append(f'        string "asim:crs" = {fmt_usda_string(georef.crs)}')
    if georef.center_lat_deg is not None:
        entries.append(
            f'        double "asim:center_lat" = {fmt_usda_float(georef.center_lat_deg)}'
        )
    if georef.center_lon_deg is not None:
        entries.append(
            f'        double "asim:center_lon" = {fmt_usda_float(georef.center_lon_deg)}'
        )
    if georef.vertical_datum is not None:
        entries.append(
            f'        string "asim:vertical_datum" = {fmt_usda_string(georef.vertical_datum)}'
        )
    return ("customLayerData = {", *entries, "    }")


def _emit_georef_root_attrs(
    roots: dict[str, UsdEmitNode], default_prim: str, georef: UsdRFGeoreference, /
) -> None:
    if not georef.is_populated:
        return
    root_node = ensure_emit_node(roots, f"/{default_prim}", "Xform")
    if georef.crs is not None:
        root_node.lines.append(f"custom string asim:crs = {fmt_usda_string(georef.crs)}")
    if georef.center_lat_deg is not None:
        root_node.lines.append(
            f"custom double asim:center_lat = {fmt_usda_float(georef.center_lat_deg)}"
        )
    if georef.center_lon_deg is not None:
        root_node.lines.append(
            f"custom double asim:center_lon = {fmt_usda_float(georef.center_lon_deg)}"
        )
    if georef.vertical_datum is not None:
        root_node.lines.append(
            f"custom string asim:vertical_datum = {fmt_usda_string(georef.vertical_datum)}"
        )


def _emit_mesh_prim(
    roots: dict[str, UsdEmitNode], mesh: UsdRFMeshPrim, inv_scale: float, /
) -> None:
    node = ensure_emit_node(roots, mesh.path, "Mesh")
    node.type_name = "Mesh"
    _emit_xform_lines(
        node, mesh.translation, mesh.orientation_wxyz, mesh.scale, inv_scale
    )
    scaled_pts = (mesh.vertices * inv_scale).tolist()
    counts = [3] * mesh.triangle_count
    indices = mesh.triangles.reshape((-1,)).tolist()
    node.lines.append(f"point3f[] points = {fmt_usda_vec_list(scaled_pts)}")
    node.lines.append(f"int[] faceVertexCounts = {fmt_usda_int_list(counts)}")
    node.lines.append(f"int[] faceVertexIndices = {fmt_usda_int_list(indices)}")
    if mesh.face_material_tags:
        node.lines.append(
            f"string[] primvars:MaterialTag = {fmt_usda_str_list(mesh.face_material_tags)}"
        )
    else:
        node.lines.append(
            f"string primvars:MaterialTag = {fmt_usda_string(mesh.material_tag)}"
        )
    if mesh.surface_tag is not None:
        node.lines.append(
            f"string primvars:SurfaceTag = {fmt_usda_string(mesh.surface_tag)}"
        )
    if mesh.face_surface_hashes is not None:
        node.lines.append(
            "uint64[] primvars:GlobalSurfaceHash = "
            f"{fmt_usda_int_list([int(v) for v in mesh.face_surface_hashes.tolist()])}"
        )
    elif mesh.global_surface_hash is not None:
        node.lines.append(
            f"uint64 primvars:GlobalSurfaceHash = {int(mesh.global_surface_hash)}"
        )
    node.lines.append(f"custom bool AerialRFMesh = {str(mesh.rf_mesh).lower()}")
    node.lines.append(f"custom bool AerialRFDiffuse = {str(mesh.rf_diffuse).lower()}")
    node.lines.append(
        f"custom bool AerialRFDiffraction = {str(mesh.rf_diffraction).lower()}"
    )
    node.lines.append(
        f"custom bool AerialRFTransmission = {str(mesh.rf_transmission).lower()}"
    )
    if mesh.rf_ds is not None:
        node.lines.append(f"custom double AerialRFdS = {fmt_usda_float(mesh.rf_ds)}")


def _emit_vegetation_prim(
    roots: dict[str, UsdEmitNode], veg: UsdRFVegetationInstance, inv_scale: float, /
) -> None:
    node = ensure_emit_node(roots, veg.path, "PointInstancer")
    node.type_name = "PointInstancer"
    node.lines.append('uniform token[] xformOpOrder = ["!resetXformStack!"]')
    scaled_pos = (veg.positions * inv_scale).tolist()
    node.lines.append(f"point3f[] positions = {fmt_usda_vec_list(scaled_pos)}")
    node.lines.append(f"float3[] scales = {fmt_usda_vec_list(veg.scales.tolist())}")
    node.lines.append(
        f"quath[] orientations = {fmt_usda_vec_list(veg.orientations_wxyz.tolist())}"
    )
    node.lines.append(
        f"int[] protoIndices = {fmt_usda_int_list([int(v) for v in veg.proto_indices.tolist()])}"
    )
    if veg.material_hash is not None:
        node.lines.append(
            f"custom uint64 vegetation:MaterialHash = {int(veg.material_hash)}"
        )
    node.lines.append(
        f"custom string vegetation:MaterialTag = {fmt_usda_string(veg.material_tag)}"
    )
    node.lines.append(
        f"custom double vegetation:CanopyRadius = {fmt_usda_float(veg.canopy_radius_m * inv_scale)}"
    )


def encode_usd_rf_usda(document: UsdRFSceneDocument, /) -> str:
    """Serialize one ``UsdRFSceneDocument`` into deterministic canonical ``.usda`` text."""
    if not isinstance(document, UsdRFSceneDocument):
        raise TypeError("document must be a UsdRFSceneDocument.")
    inv_scale = 1.0 / document.meters_per_unit
    roots: dict[str, UsdEmitNode] = {}
    ensure_emit_node(roots, f"/{document.default_prim}", "Xform")
    _emit_georef_root_attrs(roots, document.default_prim, document.georeference)
    for mesh in document.meshes:
        _emit_mesh_prim(roots, mesh, inv_scale)
    for veg in document.vegetation:
        _emit_vegetation_prim(roots, veg, inv_scale)
    return render_usda_stage(
        roots,
        default_prim=document.default_prim,
        meters_per_unit=document.meters_per_unit,
        up_axis=document.up_axis,
        extra_stage_metadata=_format_georef_stage_metadata(document.georeference),
    )


def read_usd_rf_scene(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    format_kind: UsdRFFormatKind | None = None,
    allow_external_layers: bool = True,
    require_lossless: bool = False,
) -> tuple[UsdRFSceneDocument, AdapterReport]:
    """Read one bounded OpenUSD RF scene (``.usda`` Tier 1 or ``.usdc``/``.usd`` Tier 2)."""
    resolved_limits = _resolve_limits(limits)
    if not isinstance(allow_external_layers, bool):
        raise TypeError("allow_external_layers must be a bool.")
    if not isinstance(require_lossless, bool):
        raise TypeError("require_lossless must be a bool.")
    resource, root_path, source_dir = _admit_source(source, trusted_root, resolved_limits)
    fmt = detect_usd_format_kind(
        resource.data, resource.manifest.source_path, format_kind, fail=_fail
    )
    losses = _LossCollector(resolved_limits.max_losses, [])
    stage = _parse_stage_from_bytes(
        resource.data,
        fmt,
        resolved_limits,
        losses,
        allow_external_layers,
        root_path,
        source_dir,
    )
    root_key = (
        resource.manifest.file_device,
        resource.manifest.file_inode,
        resource.manifest.content_sha256,
    )
    _compose_external_layers(
        stage,
        source_dir,
        root_path,
        resolved_limits,
        losses,
        allow_external_layers,
        [resolved_limits.max_bytes - len(resource.data)],
        {root_key},
        resolved_limits.max_depth,
    )
    default_prim = str(
        stage.metadata.get("defaultPrim")
        or (stage.root_prims[0].name if stage.root_prims else "World")
    )
    mpu = (
        1.0
        if "metersPerUnit" not in stage.metadata
        else _coerce_float(stage.metadata["metersPerUnit"], "metersPerUnit")
    )
    if mpu <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, "USD metersPerUnit must be positive.")
    up_raw = stage.metadata.get("upAxis", "Z")
    up_axis = parse(str(up_raw), UsdRFUpAxis, "upAxis")
    georef = _extract_georeference(stage, losses)

    meshes: list[UsdRFMeshPrim] = []
    vegetation: list[UsdRFVegetationInstance] = []
    _walk_prims_to_rf(
        stage.root_prims,
        np.eye(4, dtype=np.float64),
        mpu,
        meshes,
        vegetation,
        losses,
        True,
    )
    try:
        accounted = account_bounded_resource(
            resource,
            depth=stage.max_depth,
            nodes=stage.prim_count,
            attributes=stage.attribute_count,
            losses=len(losses.items),
        )
    except ResourceReadError as error:
        _resource_failure(error)

    document = UsdRFSceneDocument(
        meshes,
        vegetation=vegetation,
        default_prim=default_prim,
        meters_per_unit=mpu,
        up_axis=up_axis,
        georeference=georef,
        resource_manifest=accounted.manifest,
    )
    source_id = canonical_fingerprint(
        {
            "kind": "openusd-rf-source",
            "format": fmt,
            "content_sha256": accounted.manifest.content_sha256,
            "size_bytes": accounted.manifest.size_bytes,
        }
    )
    status = AdapterStatus.DECLARED_LOSS if losses.items else AdapterStatus.LOSSLESS
    report = AdapterReport(
        status,
        "openusd-rf",
        "phydrax-usd-rf-document",
        source_id=source_id,
        target_id=document.document_id,
        stage="import",
        source_profile=AdapterFormatProfile(
            "openusd-rf", qualifiers={"format": fmt, "profile": "openusd-rf-scene"}
        ),
        target_profile=AdapterFormatProfile("phydrax-usd-rf-document"),
        coordinate_mapping=(
            f"USD metersPerUnit={mpu} scaled to SI meters",
            f"USD upAxis={up_axis} preserved in world frame",
        ),
        preserved_fields=(
            "UsdGeom.Mesh vertices, triangles, and world transforms",
            "primvars:MaterialTag, primvars:SurfaceTag, and primvars:GlobalSurfaceHash",
            "AerialRFMesh, AerialRFDiffuse, AerialRFDiffraction, AerialRFTransmission, AerialRFdS",
            "PointInstancer vegetation canopies and vegetation:MaterialHash",
            "asim:crs, asim:center_lat, asim:center_lon, asim:vertical_datum",
        ),
        assumptions=(
            "Host-only bounded read through read_bounded_resource",
            "External subLayers/references/payload confined strictly beneath trusted_root",
        ),
        losses=losses.items,
        requirements=(AdapterRequirement(_CAP_USD_RF_SCENE.semantic_id, required=True),),
        capabilities=(_CAP_USD_RF_SCENE, _CAP_USD_RF_VEGETATION, _CAP_USD_RF_GEOREF),
    )
    if require_lossless and losses.items:
        raise UsdRFAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Lossless OpenUSD RF import requested, but unsupported or dropped elements were encountered.",
            report=report,
        )
    return document, report


@checked
def write_usd_rf_scene(
    document: UsdRFSceneDocument,
    destination: str | os.PathLike[str],
    /,
    *,
    format_kind: UsdRFFormatKind = "usda",
    mode: PublicationMode = "exclusive",
    limits: ResourceLimits | None = None,
) -> tuple[PublicationReceipt, AdapterReport]:
    """Serialize one ``UsdRFSceneDocument`` and publish atomically via ``publish_bytes``."""
    resolved_limits = _resolve_limits(limits)
    fmt = parse(format_kind, UsdRFFormatKind, "format_kind")
    pub_mode = parse(mode, PublicationMode, "mode")
    usda_text = encode_usd_rf_usda(document)
    match fmt:
        case "usda":
            payload = usda_text.encode("utf-8")
        case "usdc" | "usd":
            payload = export_pxr_binary_stage(
                usda_text,
                fmt,
                lambda cap: require_pxr_modules(cap, fail=_fail),
                fail=_fail,
            )
        case _ as unreachable:
            assert_never(unreachable)
    if len(payload) > resolved_limits.max_bytes:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Serialized OpenUSD RF payload ({len(payload)} bytes) exceeds "
            f"max_bytes={resolved_limits.max_bytes}.",
        )
    receipt = publish_bytes(
        destination,
        payload,
        maximum_bytes=resolved_limits.max_bytes,
        mode=pub_mode,
    )
    target_id = canonical_fingerprint(
        {
            "kind": "openusd-rf-output",
            "format": fmt,
            "content_sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "phydrax-usd-rf-document",
        "openusd-rf",
        source_id=document.document_id,
        target_id=target_id,
        stage="export",
        source_profile=AdapterFormatProfile("phydrax-usd-rf-document"),
        target_profile=AdapterFormatProfile(
            "openusd-rf", qualifiers={"format": fmt, "profile": "openusd-rf-scene"}
        ),
        coordinate_mapping=(
            f"SI meters scaled to USD metersPerUnit={document.meters_per_unit}",
            f"World upAxis={document.up_axis}",
        ),
        preserved_fields=(
            "UsdGeom.Mesh vertices, triangles, and transforms",
            "primvars:MaterialTag, primvars:SurfaceTag, and primvars:GlobalSurfaceHash",
            "AerialRF* flags",
            "PointInstancer vegetation canopies",
            "asim:* georeference metadata",
        ),
        assumptions=("Atomic publication through publish_bytes",),
        requirements=(AdapterRequirement(_CAP_USD_RF_SCENE.semantic_id, required=True),),
        capabilities=(_CAP_USD_RF_SCENE, _CAP_USD_RF_VEGETATION, _CAP_USD_RF_GEOREF),
    )
    return receipt, report


__all__ = [
    "DEFAULT_USD_RF_LIMITS",
    "UsdRFAdapterError",
    "UsdRFFormatKind",
    "UsdRFGeoreference",
    "UsdRFMeshPrim",
    "UsdRFSceneDocument",
    "UsdRFTriangleDim",
    "UsdRFUpAxis",
    "UsdRFVegetationDim",
    "UsdRFVegetationInstance",
    "UsdRFVertexDim",
    "encode_usd_rf_usda",
    "read_usd_rf_scene",
    "write_usd_rf_scene",
]
