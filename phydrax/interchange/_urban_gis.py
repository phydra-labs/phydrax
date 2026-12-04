#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Zero-dependency bounded Urban Vector GIS-to-3D-Physics scene synthesis.

Ingests bounded GeoJSON building footprints, CityGML LoD1/LoD2 XML semantic
surfaces, and OpenStreetMap ``.osm`` XML footprints; fuses footprints with
optional terrain elevation (:class:`QualifiedGeospatialGrid`); enforces strict
vertical-datum and non-ballpark coordinate transforms via
:mod:`phydrax.interchange._coordinate_transform`; prunes duplicate and
collinear footprint corners; grounds buildings onto terrain; runs Wave 1
:func:`condition_surface_for_wave_propagation`; filters to an optional spatial
tile window; assigns 64-bit :mod:`phydrax.geometry._surface_hash` keys; and
lowers cleanly to :class:`SurfaceModel`, :class:`PreparedSceneQuery`, and
:class:`PropagationScene`.
"""

from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never, final, get_args, Literal, Never, TypeAliasType

import equinox as eqx
import numpy as np

from .._document_resource import decode_json_resource, decode_xml_resource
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
from .._meshcore import _codecs as _native_codecs
from .._physical import SpatialCoordinateContract
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization._cell_complex import PolygonalConnectivity
from ..electromagnetics.propagation._materials import (
    builtin_itu_rf_material,
    ITUMaterialName,
    RFMaterialSpec,
)
from ..electromagnetics.propagation._scene import (
    build_propagation_scene,
    PropagationScene,
    TransceiverPlacement,
)
from ..geometry._scene_query import (
    PreparedSceneQuery,
    SceneQueryPlan,
    SceneShapeEntry,
)
from ..geometry._surface_hash import (
    encode_octahedral_morton_hash,
    encode_surface_class_hash,
    SpatialSurfaceHashConfig,
    SurfaceHashClass,
)
from ..geometry._triangle_ray import TriangleRayQueryPlan
from ..geometry._wedges import WedgeExtractionPolicy
from ..geometry.surface._conditioning import (
    condition_surface_for_wave_propagation,
    extrude_footprint_surface,
    MeshConditioningEvidence,
    MeshConditioningPolicy,
)
from ..geometry.surface._contracts import SurfaceMetadata
from ..geometry.surface._model import SurfaceModel
from ..typing import (
    as_host_array,
    checked,
    ConvertibleToArray,
    Dim,
    HostFloat64,
    parse,
    Scope,
    Size,
)
from ._coordinate_transform import (
    CoordinateTransformPlan,
    execute_coordinate_transform,
    VerticalDatumMode,
)
from ._geospatial import GeospatialTransform, QualifiedGeospatialGrid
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


type UrbanSourceKind = Literal["geojson", "citygml", "osm-xml", "explicit"]
type UrbanWindowCoordinateKind = Literal["projected", "geographic"]
type CityGMLSurfaceKind = Literal[
    "WallSurface",
    "RoofSurface",
    "GroundSurface",
    "ClosureSurface",
    "OuterCeilingSurface",
    "OuterFloorSurface",
    "Window",
    "Door",
    "GenericSurface",
]

DEFAULT_URBAN_GIS_LIMITS: ResourceLimits = ResourceLimits(
    max_bytes=64 * 1024 * 1024,
    max_depth=64,
    max_nodes=500_000,
    max_attributes=1_000_000,
    max_losses=8_192,
)

_CAP_URBAN_GIS = AdapterCapability("urban-gis.building-scene")
_CAP_CITYGML_SEMANTICS = AdapterCapability("citygml.semantic-surfaces")
_CAP_ID_UNKNOWN = AdapterCapability("urban-gis.unsupported-feature").capability_id


def _literal_values(alias: object, /) -> frozenset[str]:
    target = alias.__value__ if isinstance(alias, TypeAliasType) else alias
    return frozenset(str(item) for item in get_args(target))


_ITU_MATERIAL_SET: frozenset[str] = _literal_values(ITUMaterialName)
_CITYGML_SURFACE_SET: frozenset[str] = _literal_values(CityGMLSurfaceKind)
_WGS84_A: float = 6_378_137.0
_WGS84_E2: float = 6.694_379_990_141_316e-3
_WGS84_VERTICAL_DATUMS: frozenset[str] = frozenset(
    ("wgs84", "wgs 84", "wgs84-ellipsoid", "wgs84_ellipsoid", "ellipsoidal")
)
_HEIGHT_RE: re.Pattern[str] = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(m|ft|feet)?\s*$", re.I
)


class FootprintVertexDim(Dim, minimum=3):
    """Number of vertices in one closed 2D building footprint polygon."""


class SemanticRingVertexDim(Dim, minimum=3):
    """Number of vertices in one 3D CityGML semantic polygon ring."""


class UrbanGISAdapterError(AdapterError):
    """Fail-closed Urban GIS interchange and synthesis error."""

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
    raise UrbanGISAdapterError(status, message)


def _resource_failure(error: ResourceReadError, /) -> Never:
    status = (
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        if error.reason == "policy"
        else AdapterStatus.INCONSISTENT_SOURCE
        if error.reason == "inconsistent"
        else AdapterStatus.MALFORMED_SOURCE
    )
    raise UrbanGISAdapterError(status, str(error)) from error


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
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be non-empty.")
    return cleaned


def _optional_str(value: str | None, name: str, /) -> str | None:
    return None if value is None else _nonempty_str(value, name)


def citygml_surface_to_itu_material(
    surface_kind: CityGMLSurfaceKind, /
) -> ITUMaterialName:
    """Map one CityGML semantic surface class to its canonical ITU-R P.2040 material."""
    kind = parse(surface_kind, CityGMLSurfaceKind, "surface_kind")
    match kind:
        case "WallSurface":
            return "concrete"
        case "RoofSurface":
            return "brick"
        case "GroundSurface":
            return "medium_dry_ground"
        case "ClosureSurface":
            return "concrete"
        case "OuterCeilingSurface":
            return "ceiling_board"
        case "OuterFloorSurface":
            return "concrete_floor"
        case "Window":
            return "glass"
        case "Door":
            return "wood"
        case "GenericSurface":
            return "concrete"
        case _ as unreachable:
            assert_never(unreachable)


def _normalize_material_tag(raw: str | None, fallback: str, /) -> str:
    if raw is None or not str(raw).strip():
        return fallback
    cleaned = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    for prefix in ("itu_", "mat_itu_"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    aliases = {
        "stone": "concrete",
        "masonry": "brick",
        "cement_block": "concrete",
        "timber": "wood",
        "steel": "metal",
        "aluminium": "metal",
        "aluminum": "metal",
        "soil": "medium_dry_ground",
        "earth": "medium_dry_ground",
        "asphalt": "concrete",
        "tile": "brick",
        "tiles": "brick",
        "slate": "brick",
    }
    return aliases.get(cleaned, cleaned)


def _strip_closing_vertex(pts: np.ndarray, tol: float = 1.0e-12, /) -> np.ndarray:
    if pts.shape[0] >= 2 and float(np.linalg.norm(pts[0] - pts[-1])) <= tol:
        return pts[:-1]
    return pts


def _parse_height_value(raw: object, /) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float, np.integer, np.floating)):
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else None
    if isinstance(raw, str):
        match = _HEIGHT_RE.match(raw)
        if match is None:
            return None
        val = float(match.group(1))
        unit = (match.group(2) or "m").lower()
        if unit in ("ft", "feet"):
            val *= 0.3048
        return val if math.isfinite(val) and val > 0.0 else None
    return None


def _parse_optional_elevation(raw: object, /) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float, np.integer, np.floating)):
        val = float(raw)
        return val if math.isfinite(val) else None
    if isinstance(raw, str):
        match = _HEIGHT_RE.match(raw)
        if match is None:
            return None
        val = float(match.group(1))
        unit = (match.group(2) or "m").lower()
        if unit in ("ft", "feet"):
            val *= 0.3048
        return val if math.isfinite(val) else None
    return None


def _parse_levels_value(raw: object, /) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, np.integer)):
        ival = int(raw)
        return ival if ival > 0 else None
    if isinstance(raw, (float, np.floating)):
        if math.isfinite(float(raw)) and float(raw) > 0.0:
            return max(1, round(float(raw)))
        return None
    if isinstance(raw, str):
        try:
            fval = float(raw.strip())
        except ValueError:
            return None
        if math.isfinite(fval) and fval > 0.0:
            return max(1, round(fval))
    return None


# ---------------------------------------------------------------------------
# Immutable Urban GIS data models and policies.
# ---------------------------------------------------------------------------


@final
class UrbanBoundingWindow(StrictModule, NonTrainableState):
    """Axis-aligned spatial bounding window for S2 tile or projected clipping."""

    x_min: float = eqx.field(static=True)
    y_min: float = eqx.field(static=True)
    x_max: float = eqx.field(static=True)
    y_max: float = eqx.field(static=True)
    coordinate_kind: UrbanWindowCoordinateKind = eqx.field(static=True)
    tile_label: str | None = eqx.field(static=True)
    window_id: str = eqx.field(static=True)

    def __init__(
        self,
        x_min: float,
        y_min: float,
        x_max: float,
        y_max: float,
        /,
        *,
        coordinate_kind: UrbanWindowCoordinateKind = "projected",
        tile_label: str | None = None,
    ) -> None:
        x0 = _finite_float(x_min, "x_min")
        y0 = _finite_float(y_min, "y_min")
        x1 = _finite_float(x_max, "x_max")
        y1 = _finite_float(y_max, "y_max")
        ckind = parse(coordinate_kind, UrbanWindowCoordinateKind, "coordinate_kind")
        if x0 == x1 or y0 >= y1 or (ckind == "projected" and x0 > x1):
            raise ValueError("Invalid projected or geographic bounding window extent.")
        if ckind == "geographic" and (
            y0 < -90.0
            or y1 > 90.0
            or not -180.0 <= x0 <= 180.0
            or not -180.0 <= x1 <= 180.0
        ):
            raise ValueError(
                "Geographic UrbanBoundingWindow must satisfy lon in [-180, 180] and lat in [-90, 90]."
            )
        label = _optional_str(tile_label, "tile_label")
        self.x_min = x0
        self.y_min = y0
        self.x_max = x1
        self.y_max = y1
        self.coordinate_kind = ckind
        self.tile_label = label
        self.window_id = canonical_fingerprint(
            {
                "kind": "urban-bounding-window",
                "bounds": [x0, y0, x1, y1],
                "coordinate_kind": ckind,
                "tile_label": label,
            }
        )

    @classmethod
    def from_s2_latlon_box(
        cls,
        lat_min_deg: float,
        lon_min_deg: float,
        lat_max_deg: float,
        lon_max_deg: float,
        /,
        *,
        tile_label: str | None = None,
    ) -> UrbanBoundingWindow:
        """Construct a geographic box; reversed longitude bounds cross the antimeridian."""
        return cls(
            lon_min_deg,
            lat_min_deg,
            lon_max_deg,
            lat_max_deg,
            coordinate_kind="geographic",
            tile_label=tile_label,
        )

    def contains_centroid(self, cx: float, cy: float, /) -> bool:
        in_x = (
            self.x_min <= cx <= self.x_max
            if self.x_min < self.x_max
            else cx >= self.x_min or cx <= self.x_max
        )
        return in_x and self.y_min <= cy <= self.y_max


@final
class UrbanSemanticSurface(StrictModule, NonTrainableState):
    """One 3D CityGML semantic polygon surface (Wall/Roof/Ground/Window/Door)."""

    __strict_contract__ = True

    ring_xyz: HostFloat64[SemanticRingVertexDim, Literal[3]]
    surface_id: str = eqx.field(static=True)
    surface_kind: CityGMLSurfaceKind = eqx.field(static=True)
    material_tag: str = eqx.field(static=True)
    vertex_count: Size[SemanticRingVertexDim] = eqx.field(static=True)
    semantic_surface_id: str = eqx.field(static=True)

    def __init__(
        self,
        surface_id: str,
        surface_kind: CityGMLSurfaceKind,
        ring_xyz: ConvertibleToArray,
        /,
        *,
        material_tag: str | None = None,
    ) -> None:
        sid = _nonempty_str(surface_id, "surface_id")
        kind = parse(surface_kind, CityGMLSurfaceKind, "surface_kind")
        raw = _strip_closing_vertex(np.array(ring_xyz, dtype=np.float64, copy=True))
        ring = as_host_array(
            raw, HostFloat64[SemanticRingVertexDim, Literal[3]], "ring_xyz"
        )
        if not np.all(np.isfinite(ring)):
            raise ValueError("UrbanSemanticSurface ring_xyz must be finite.")
        ring.setflags(write=False)
        mat = (
            citygml_surface_to_itu_material(kind)
            if material_tag is None
            else _nonempty_str(material_tag, "material_tag")
        )
        self.ring_xyz = ring
        self.surface_id = sid
        self.surface_kind = kind
        self.material_tag = mat
        self.vertex_count = ring.shape[0]
        self.semantic_surface_id = canonical_fingerprint(
            {
                "kind": "urban-semantic-surface",
                "surface_id": sid,
                "surface_kind": kind,
                "material_tag": mat,
                "ring_xyz": array_bytes_digest(ring),
            }
        )


@final
class UrbanBuildingFootprint(StrictModule, NonTrainableState):
    """One vector building footprint with height/level/material and optional LoD2 shell."""

    __strict_contract__ = True

    polygon_xy: HostFloat64[FootprintVertexDim, Literal[2]]
    semantic_surfaces: tuple[UrbanSemanticSurface, ...]
    building_id: str = eqx.field(static=True)
    height_m: float | None = eqx.field(static=True)
    levels: int | None = eqx.field(static=True)
    base_elevation_m: float | None = eqx.field(static=True)
    roof_elevation_m: float | None = eqx.field(static=True)
    wall_material_tag: str = eqx.field(static=True)
    roof_material_tag: str = eqx.field(static=True)
    ground_material_tag: str = eqx.field(static=True)
    vertex_count: Size[FootprintVertexDim] = eqx.field(static=True)
    footprint_id: str = eqx.field(static=True)

    def __init__(
        self,
        building_id: str,
        polygon_xy: ConvertibleToArray,
        /,
        *,
        height_m: float | None = None,
        levels: int | None = None,
        base_elevation_m: float | None = None,
        roof_elevation_m: float | None = None,
        wall_material_tag: str = "concrete",
        roof_material_tag: str = "brick",
        ground_material_tag: str = "medium_dry_ground",
        semantic_surfaces: Sequence[UrbanSemanticSurface] = (),
    ) -> None:
        bid = _nonempty_str(building_id, "building_id")
        raw_poly = _strip_closing_vertex(
            np.array(polygon_xy, dtype=np.float64, copy=True)
        )
        scope = Scope()
        poly = as_host_array(
            raw_poly,
            HostFloat64[FootprintVertexDim, Literal[2]],
            "polygon_xy",
            scope=scope,
        )
        if not np.all(np.isfinite(poly)):
            raise ValueError("UrbanBuildingFootprint polygon_xy must be finite.")
        poly.setflags(write=False)
        h_val = None if height_m is None else _positive_finite_float(height_m, "height_m")
        lvl_val: int | None = None
        if levels is not None:
            if isinstance(levels, bool) or not isinstance(levels, (int, np.integer)):
                raise TypeError("levels must be an integer or None.")
            lvl_val = int(levels)
            if lvl_val <= 0:
                raise ValueError("levels must be positive.")
        base_z = (
            None
            if base_elevation_m is None
            else _finite_float(base_elevation_m, "base_elevation_m")
        )
        roof_z = (
            None
            if roof_elevation_m is None
            else _finite_float(roof_elevation_m, "roof_elevation_m")
        )
        if base_z is not None and roof_z is not None and roof_z <= base_z:
            raise ValueError("roof_elevation_m must exceed base_elevation_m.")
        surf_tuple = tuple(semantic_surfaces)
        if not all(isinstance(s, UrbanSemanticSurface) for s in surf_tuple):
            raise TypeError("semantic_surfaces must contain UrbanSemanticSurface values.")
        wall_m = _nonempty_str(wall_material_tag, "wall_material_tag")
        roof_m = _nonempty_str(roof_material_tag, "roof_material_tag")
        ground_m = _nonempty_str(ground_material_tag, "ground_material_tag")

        self.polygon_xy = poly
        self.semantic_surfaces = surf_tuple
        self.building_id = bid
        self.height_m = h_val
        self.levels = lvl_val
        self.base_elevation_m = base_z
        self.roof_elevation_m = roof_z
        self.wall_material_tag = wall_m
        self.roof_material_tag = roof_m
        self.ground_material_tag = ground_m
        self.vertex_count = poly.shape[0]
        self.footprint_id = canonical_fingerprint(
            {
                "kind": "urban-building-footprint",
                "building_id": bid,
                "polygon_xy": array_bytes_digest(poly),
                "height_m": h_val,
                "levels": lvl_val,
                "base_elevation_m": base_z,
                "roof_elevation_m": roof_z,
                "materials": [wall_m, roof_m, ground_m],
                "semantic_surfaces": [s.semantic_surface_id for s in surf_tuple],
            }
        )

    def resolved_height_m(
        self, default_level_height_m: float, default_building_height_m: float, /
    ) -> float:
        if self.roof_elevation_m is not None and self.base_elevation_m is not None:
            return self.roof_elevation_m - self.base_elevation_m
        if self.height_m is not None:
            return self.height_m
        if self.levels is not None:
            return float(self.levels) * default_level_height_m
        return default_building_height_m


@final
class UrbanSceneBuilderPolicy(StrictModule, NonTrainableState):
    """Policy controlling corner pruning, grounding, conditioning, and datum checks."""

    default_level_height_m: float = eqx.field(static=True)
    default_building_height_m: float = eqx.field(static=True)
    collinear_angle_tolerance_deg: float = eqx.field(static=True)
    duplicate_vertex_tolerance_m: float = eqx.field(static=True)
    conditioning_policy: MeshConditioningPolicy = eqx.field(static=True)
    s2_bbox_window: UrbanBoundingWindow | None = eqx.field(static=True)
    reject_ballpark_transforms: bool = eqx.field(static=True)
    vertical_datum_mode: VerticalDatumMode = eqx.field(static=True)
    include_terrain_surface: bool = eqx.field(static=True)
    ground_skirt_depth_m: float = eqx.field(static=True)
    terrain_material_tag: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        default_level_height_m: float = 3.0,
        default_building_height_m: float = 9.0,
        collinear_angle_tolerance_deg: float = 4.5,
        duplicate_vertex_tolerance_m: float = 1.0e-3,
        conditioning_policy: MeshConditioningPolicy | None = None,
        s2_bbox_window: UrbanBoundingWindow
        | tuple[float, float, float, float]
        | None = None,
        reject_ballpark_transforms: bool = True,
        vertical_datum_mode: VerticalDatumMode = "preserve",
        include_terrain_surface: bool = True,
        ground_skirt_depth_m: float = 0.0,
        terrain_material_tag: str = "medium_dry_ground",
    ) -> None:
        lvl_h = _positive_finite_float(default_level_height_m, "default_level_height_m")
        def_h = _positive_finite_float(
            default_building_height_m, "default_building_height_m"
        )
        ang_tol = _finite_float(
            collinear_angle_tolerance_deg, "collinear_angle_tolerance_deg"
        )
        if ang_tol < 0.0 or ang_tol >= 90.0:
            raise ValueError("collinear_angle_tolerance_deg must lie in [0, 90).")
        dup_tol = _finite_float(
            duplicate_vertex_tolerance_m, "duplicate_vertex_tolerance_m"
        )
        if dup_tol < 0.0:
            raise ValueError("duplicate_vertex_tolerance_m must be nonnegative.")
        if conditioning_policy is not None and not isinstance(
            conditioning_policy, MeshConditioningPolicy
        ):
            raise TypeError(
                "conditioning_policy must be a MeshConditioningPolicy or None."
            )
        cond_pol = (
            MeshConditioningPolicy(enforce_manifold_shell=True, repair_winding=True)
            if conditioning_policy is None
            else conditioning_policy
        )
        window: UrbanBoundingWindow | None
        if s2_bbox_window is None:
            window = None
        elif isinstance(s2_bbox_window, UrbanBoundingWindow):
            window = s2_bbox_window
        elif isinstance(s2_bbox_window, tuple) and len(s2_bbox_window) == 4:
            window = UrbanBoundingWindow(
                s2_bbox_window[0],
                s2_bbox_window[1],
                s2_bbox_window[2],
                s2_bbox_window[3],
            )
        else:
            raise TypeError(
                "s2_bbox_window must be an UrbanBoundingWindow, 4-tuple, or None."
            )
        if not isinstance(reject_ballpark_transforms, bool):
            raise TypeError("reject_ballpark_transforms must be a bool.")
        v_mode = parse(vertical_datum_mode, VerticalDatumMode, "vertical_datum_mode")
        if not isinstance(include_terrain_surface, bool):
            raise TypeError("include_terrain_surface must be a bool.")
        skirt = _finite_float(ground_skirt_depth_m, "ground_skirt_depth_m")
        if skirt < 0.0:
            raise ValueError("ground_skirt_depth_m must be nonnegative.")
        t_mat = _nonempty_str(terrain_material_tag, "terrain_material_tag")

        self.default_level_height_m = lvl_h
        self.default_building_height_m = def_h
        self.collinear_angle_tolerance_deg = ang_tol
        self.duplicate_vertex_tolerance_m = dup_tol
        self.conditioning_policy = cond_pol
        self.s2_bbox_window = window
        self.reject_ballpark_transforms = reject_ballpark_transforms
        self.vertical_datum_mode = v_mode
        self.include_terrain_surface = include_terrain_surface
        self.ground_skirt_depth_m = skirt
        self.terrain_material_tag = t_mat
        self.policy_id = canonical_fingerprint(
            {
                "kind": "urban-scene-builder-policy",
                "default_level_height_m": lvl_h,
                "default_building_height_m": def_h,
                "collinear_angle_tolerance_deg": ang_tol,
                "duplicate_vertex_tolerance_m": dup_tol,
                "conditioning_policy": cond_pol.policy_id,
                "s2_bbox_window": None if window is None else window.window_id,
                "reject_ballpark_transforms": reject_ballpark_transforms,
                "vertical_datum_mode": v_mode,
                "include_terrain_surface": include_terrain_surface,
                "ground_skirt_depth_m": skirt,
                "terrain_material_tag": t_mat,
            }
        )


@final
class UrbanSceneDocument(StrictModule, NonTrainableState):
    """Canonical host-only collection of vector GIS buildings and CRS metadata."""

    source_kind: UrbanSourceKind = eqx.field(static=True)
    buildings: tuple[UrbanBuildingFootprint, ...]
    crs: str | None = eqx.field(static=True)
    vertical_datum: str | None = eqx.field(static=True)
    is_geographic_lonlat: bool = eqx.field(static=True)
    reference_lat_deg: float | None = eqx.field(static=True)
    reference_lon_deg: float | None = eqx.field(static=True)
    resource_manifest: ResourceManifest | None = eqx.field(static=True)
    document_id: str = eqx.field(static=True)

    def __init__(
        self,
        buildings: Sequence[UrbanBuildingFootprint],
        /,
        *,
        source_kind: UrbanSourceKind = "explicit",
        crs: str | None = None,
        vertical_datum: str | None = None,
        is_geographic_lonlat: bool = False,
        reference_lat_deg: float | None = None,
        reference_lon_deg: float | None = None,
        resource_manifest: ResourceManifest | None = None,
    ) -> None:
        src_kind = parse(source_kind, UrbanSourceKind, "source_kind")
        b_tuple = tuple(buildings)
        if not all(isinstance(b, UrbanBuildingFootprint) for b in b_tuple):
            raise TypeError("buildings must contain UrbanBuildingFootprint values.")
        if len({b.building_id for b in b_tuple}) != len(b_tuple):
            raise ValueError("UrbanSceneDocument building_id values must be unique.")
        if not isinstance(is_geographic_lonlat, bool):
            raise TypeError("is_geographic_lonlat must be a bool.")
        if resource_manifest is not None and not isinstance(
            resource_manifest, ResourceManifest
        ):
            raise TypeError("resource_manifest must be a ResourceManifest or None.")
        crs_ = _optional_str(crs, "crs")
        vd_ = _optional_str(vertical_datum, "vertical_datum")
        ref_lat = (
            None
            if reference_lat_deg is None
            else _finite_float(reference_lat_deg, "reference_lat_deg")
        )
        ref_lon = (
            None
            if reference_lon_deg is None
            else _finite_float(reference_lon_deg, "reference_lon_deg")
        )
        if ref_lat is not None and (ref_lat < -90.0 or ref_lat > 90.0):
            raise ValueError("reference_lat_deg must lie in [-90, 90].")
        if ref_lon is not None and (ref_lon < -180.0 or ref_lon > 180.0):
            raise ValueError("reference_lon_deg must lie in [-180, 180].")

        sorted_buildings = tuple(sorted(b_tuple, key=lambda item: item.building_id))
        self.source_kind = src_kind
        self.buildings = sorted_buildings
        self.crs = crs_
        self.vertical_datum = vd_
        self.is_geographic_lonlat = is_geographic_lonlat
        self.reference_lat_deg = ref_lat
        self.reference_lon_deg = ref_lon
        self.resource_manifest = resource_manifest
        self.document_id = canonical_fingerprint(
            {
                "kind": "urban-scene-document",
                "source_kind": src_kind,
                "crs": crs_,
                "vertical_datum": vd_,
                "is_geographic_lonlat": is_geographic_lonlat,
                "reference_lat_deg": ref_lat,
                "reference_lon_deg": ref_lon,
                "buildings": [b.footprint_id for b in sorted_buildings],
            }
        )


# ---------------------------------------------------------------------------
# Corner pruning, terrain interpolation, 3D LoD2 triangulation, and grounding.
# ---------------------------------------------------------------------------


def _prune_polygon_corners(
    poly_xy: np.ndarray,
    duplicate_tol_m: float,
    collinear_tol_deg: float,
    /,
) -> tuple[np.ndarray, int]:
    """Prune duplicate and near-collinear corners while keeping a valid simple ring."""
    original_count = poly_xy.shape[0]
    native_pruned = _native_codecs.urban_prune_polygon_corners(
        poly_xy, duplicate_tol_m, collinear_tol_deg
    )
    if native_pruned is not None:
        return native_pruned, original_count - native_pruned.shape[0]

    pts = [poly_xy[i] for i in range(original_count)]

    # 1. Remove consecutive duplicate / near-duplicate vertices.
    dedup: list[np.ndarray] = []
    for pt in pts:
        if not dedup or float(np.linalg.norm(pt - dedup[-1])) > duplicate_tol_m:
            dedup.append(pt)
    while (
        len(dedup) > 1 and float(np.linalg.norm(dedup[0] - dedup[-1])) <= duplicate_tol_m
    ):
        dedup.pop()
    if len(dedup) < 3:
        raise ValueError(
            "Building footprint collapses to fewer than 3 distinct vertices."
        )

    # 2. Iteratively prune collinear corners within collinear_tol_deg.
    cos_threshold = math.cos(math.radians(collinear_tol_deg))
    work = dedup
    changed = True
    while changed and len(work) > 3:
        changed = False
        n = len(work)
        next_ring: list[np.ndarray] = []
        for idx in range(n):
            prev_p = work[(idx - 1) % n]
            curr_p = work[idx]
            next_p = work[(idx + 1) % n]
            u = curr_p - prev_p
            v = next_p - curr_p
            nu = float(np.linalg.norm(u))
            nv = float(np.linalg.norm(v))
            if nu <= duplicate_tol_m or nv <= duplicate_tol_m:
                changed = True
                continue
            cos_turn = float(np.dot(u, v) / (nu * nv))
            if cos_turn >= cos_threshold and (len(next_ring) + (n - idx - 1)) >= 3:
                changed = True
                continue
            next_ring.append(curr_p)
        if len(next_ring) >= 3:
            work = next_ring
        else:
            break

    pruned = np.asarray(work, dtype=np.float64)
    return pruned, original_count - pruned.shape[0]


def _ear_clip_2d(coords: np.ndarray, /) -> list[tuple[int, int, int]]:
    """Deterministic CCW ear-clipping triangulation of a 2D simple polygon."""
    native_tris = _native_codecs.urban_ear_clip_2d(coords)
    if native_tris is not None:
        return [(int(row[0]), int(row[1]), int(row[2])) for row in native_tris.tolist()]

    n = coords.shape[0]
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += float(coords[i, 0] * coords[j, 1] - coords[j, 0] * coords[i, 1])
    if abs(area) <= 1.0e-12:
        raise ValueError("Polygon encloses zero area.")
    order = list(range(n)) if area > 0.0 else list(reversed(range(n)))
    tris: list[tuple[int, int, int]] = []
    guard = n * n + 4
    steps = 0
    while len(order) > 3 and steps < guard:
        steps += 1
        clipped = False
        m = len(order)
        for pos in range(m):
            ia, ib, ic = order[(pos - 1) % m], order[pos], order[(pos + 1) % m]
            a, b, c = coords[ia], coords[ib], coords[ic]
            cross = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1.0e-12:
                continue
            inside_any = False
            for other in order:
                if other in (ia, ib, ic):
                    continue
                p = coords[other]
                c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
                c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
                if c1 >= -1.0e-12 and c2 >= -1.0e-12 and c3 >= -1.0e-12:
                    inside_any = True
                    break
            if not inside_any:
                tris.append((ia, ib, ic))
                order.pop(pos)
                clipped = True
                break
        if not clipped:
            # Fan fallback for nearly collinear remaining chain.
            for k in range(1, len(order) - 1):
                tris.append((order[0], order[k], order[k + 1]))
            return tris
    tris.append((order[0], order[1], order[2]))
    return tris


def _newell_normal(ring_xyz: np.ndarray, /) -> np.ndarray:
    n = ring_xyz.shape[0]
    normal = np.zeros((3,), dtype=np.float64)
    for i in range(n):
        p = ring_xyz[i]
        q = ring_xyz[(i + 1) % n]
        normal[0] += (p[1] - q[1]) * (p[2] + q[2])
        normal[1] += (p[2] - q[2]) * (p[0] + q[0])
        normal[2] += (p[0] - q[0]) * (p[1] + q[1])
    norm = float(np.linalg.norm(normal))
    if norm <= 1.0e-12:
        raise ValueError("CityGML semantic polygon ring is degenerate.")
    return normal / norm


def _triangulate_lod2_shell(
    surfaces: Sequence[UrbanSemanticSurface],
    weld_tol: float,
    metadata_base: SurfaceMetadata,
    /,
) -> SurfaceModel:
    """Triangulate and weld a building's 3D CityGML semantic surfaces into ``SurfaceModel``."""
    if surfaces:
        offsets = np.empty((len(surfaces) + 1,), dtype=np.int64)
        offsets[0] = 0
        pos = 0
        ring_parts: list[np.ndarray] = []
        for idx, surf in enumerate(surfaces):
            ring = np.asarray(surf.ring_xyz, dtype=np.float64)
            ring_parts.append(ring)
            pos += ring.shape[0]
            offsets[idx + 1] = pos
        ring_xyz = np.vstack(ring_parts)
        native = _native_codecs.urban_triangulate_lod2(offsets, ring_xyz, weld_tol)
        if native is not None:
            if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
                raise ValueError(
                    native.error_message or "CityGML semantic polygon ring is degenerate."
                )
            tags_native = tuple(
                surfaces[int(sid)].material_tag for sid in native.tri_surface_ids.tolist()
            )
            meta_native = SurfaceMetadata(
                source_id=metadata_base.source_id,
                source_revision=metadata_base.source_revision,
                coordinate_contract=metadata_base.coordinate_contract,
                provenance=metadata_base.provenance,
                cell_tags=tags_native,
            )
            return SurfaceModel.from_triangles(
                native.vertices,
                native.triangles,
                meta_native,
                repair_orientation=True,
                orient_closed_outward=True,
            )

    welded_pts: list[np.ndarray] = []
    grid_buckets: dict[tuple[int, int, int], list[int]] = {}
    cell_size = max(weld_tol, 1.0e-6)
    tris: list[tuple[int, int, int]] = []
    tags: list[str] = []

    def intern_vertex(pt: np.ndarray, /) -> int:
        key = (
            round(float(pt[0]) / cell_size),
            round(float(pt[1]) / cell_size),
            round(float(pt[2]) / cell_size),
        )
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for idx in grid_buckets.get(
                        (key[0] + dx, key[1] + dy, key[2] + dz), ()
                    ):
                        if float(np.linalg.norm(welded_pts[idx] - pt)) <= max(
                            weld_tol, 1.0e-9
                        ):
                            return idx
        new_idx = len(welded_pts)
        welded_pts.append(pt)
        grid_buckets.setdefault(key, []).append(new_idx)
        return new_idx

    for surf in surfaces:
        ring = surf.ring_xyz
        normal = _newell_normal(ring)
        ref = (
            np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
            if abs(float(normal[0])) < 0.9
            else np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        )
        u_axis = np.cross(normal, ref)
        u_axis = u_axis / float(np.linalg.norm(u_axis))
        v_axis = np.cross(normal, u_axis)
        rel = ring - ring[0]
        coords_2d = np.stack((rel @ u_axis, rel @ v_axis), axis=1)
        local_tris = _ear_clip_2d(coords_2d)
        v_ids = [intern_vertex(ring[k]) for k in range(ring.shape[0])]
        for a, b, c in local_tris:
            va, vb, vc = v_ids[a], v_ids[b], v_ids[c]
            if len({va, vb, vc}) == 3:
                tris.append((va, vb, vc))
                tags.append(surf.material_tag)

    verts_arr = np.asarray(welded_pts, dtype=np.float64)
    tris_arr = np.asarray(tris, dtype=np.int32)
    meta = SurfaceMetadata(
        source_id=metadata_base.source_id,
        source_revision=metadata_base.source_revision,
        coordinate_contract=metadata_base.coordinate_contract,
        provenance=metadata_base.provenance,
        cell_tags=tuple(tags),
    )
    return SurfaceModel.from_triangles(
        verts_arr,
        tris_arr,
        meta,
        repair_orientation=True,
        orient_closed_outward=True,
    )


def _sample_terrain_grid(
    grid: QualifiedGeospatialGrid, points_xy: np.ndarray, /
) -> np.ndarray:
    """Bilinearly sample ``QualifiedGeospatialGrid`` elevation at ``(N, 2)`` points."""
    x_axis = np.asarray(grid.x, dtype=np.float64)
    y_axis = np.asarray(grid.y, dtype=np.float64)
    vals = np.asarray(grid.values, dtype=np.float64)
    valid = np.asarray(grid.valid, dtype=np.bool_)

    if x_axis[0] > x_axis[-1]:
        x_axis = x_axis[::-1]
        vals = vals[:, ::-1]
        valid = valid[:, ::-1]
    if y_axis[0] > y_axis[-1]:
        y_axis = y_axis[::-1]
        vals = vals[::-1, :]
        valid = valid[::-1, :]

    if not np.any(valid):
        raise ValueError("Terrain QualifiedGeospatialGrid contains no valid samples.")
    fill_val = float(np.mean(vals[valid]))
    filled = np.where(valid, vals, fill_val)

    nx = x_axis.shape[0]
    ny = y_axis.shape[0]
    px = np.clip(points_xy[:, 0], x_axis[0], x_axis[-1])
    py = np.clip(points_xy[:, 1], y_axis[0], y_axis[-1])

    ix1 = np.clip(np.searchsorted(x_axis, px, side="right"), 1, nx - 1)
    ix0 = ix1 - 1
    iy1 = np.clip(np.searchsorted(y_axis, py, side="right"), 1, ny - 1)
    iy0 = iy1 - 1

    tx = (px - x_axis[ix0]) / np.maximum(x_axis[ix1] - x_axis[ix0], 1.0e-15)
    ty = (py - y_axis[iy0]) / np.maximum(y_axis[iy1] - y_axis[iy0], 1.0e-15)
    v00 = filled[iy0, ix0]
    v01 = filled[iy0, ix1]
    v10 = filled[iy1, ix0]
    v11 = filled[iy1, ix1]
    return (
        (1.0 - ty) * (1.0 - tx) * v00
        + (1.0 - ty) * tx * v01
        + ty * (1.0 - tx) * v10
        + ty * tx * v11
    )


def _terrain_grid_to_surface(
    grid: QualifiedGeospatialGrid,
    window: UrbanBoundingWindow | None,
    terrain_material_tag: str,
    coordinate_contract: SpatialCoordinateContract,
    /,
) -> SurfaceModel:
    """Triangulate valid cells of a Cartesian terrain grid into an upward ``SurfaceModel``."""
    x_axis = np.asarray(grid.x, dtype=np.float64)
    y_axis = np.asarray(grid.y, dtype=np.float64)
    vals = np.asarray(grid.values, dtype=np.float64)
    valid = np.asarray(grid.valid, dtype=np.bool_)
    if x_axis[0] > x_axis[-1]:
        x_axis = x_axis[::-1]
        vals = vals[:, ::-1]
        valid = valid[:, ::-1]
    if y_axis[0] > y_axis[-1]:
        y_axis = y_axis[::-1]
        vals = vals[::-1, :]
        valid = valid[::-1, :]

    if window is not None and window.coordinate_kind == "projected":
        ix = np.flatnonzero((x_axis >= window.x_min) & (x_axis <= window.x_max))
        iy = np.flatnonzero((y_axis >= window.y_min) & (y_axis <= window.y_max))
        if ix.size >= 2 and iy.size >= 2:
            x_axis = x_axis[ix[0] : ix[-1] + 1]
            y_axis = y_axis[iy[0] : iy[-1] + 1]
            vals = vals[iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1]
            valid = valid[iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1]

    ny, nx = vals.shape
    xx, yy = np.meshgrid(x_axis, y_axis)
    verts = np.stack((xx.ravel(), yy.ravel(), vals.ravel()), axis=1).astype(np.float64)
    tris: list[tuple[int, int, int]] = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            if not (
                valid[r, c]
                and valid[r, c + 1]
                and valid[r + 1, c]
                and valid[r + 1, c + 1]
            ):
                continue
            v00 = r * nx + c
            v01 = r * nx + (c + 1)
            v10 = (r + 1) * nx + c
            v11 = (r + 1) * nx + (c + 1)
            # CCW in (x, y) -> upward (+z) normal.
            tris.append((v00, v01, v11))
            tris.append((v00, v11, v10))
    if not tris:
        raise ValueError(
            "Terrain grid has zero valid quad cells inside the active region."
        )
    tris_arr = np.asarray(tris, dtype=np.int32)
    # Compact unused vertices if cells were masked out.
    used = np.unique(tris_arr.ravel())
    remap = np.full((verts.shape[0],), -1, dtype=np.int32)
    remap[used] = np.arange(used.shape[0], dtype=np.int32)
    verts = verts[used]
    tris_arr = remap[tris_arr]
    meta = SurfaceMetadata(
        source_id=f"terrain:{grid.name}",
        source_revision=grid.grid_id[:16],
        coordinate_contract=coordinate_contract,
        provenance=("urban-gis:terrain-grid",),
        cell_tags=(terrain_material_tag,) * tris_arr.shape[0],
    )
    return SurfaceModel.from_triangles(
        verts,
        tris_arr,
        meta,
        repair_orientation=False,
        orient_closed_outward=False,
    )


def _mean_longitude_degrees(values: np.ndarray, /) -> float:
    angles = np.radians(values)
    return math.degrees(math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))


def _geographic_to_local_enu(
    lonlat: np.ndarray, ref_lat_deg: float, ref_lon_deg: float, /
) -> np.ndarray:
    """Project WGS84 ``(lon_deg, lat_deg)`` to local tangent-plane ENU meters."""
    phi = math.radians(ref_lat_deg)
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    denom = math.sqrt(1.0 - _WGS84_E2 * sin_p * sin_p)
    n_rad = _WGS84_A / denom
    m_rad = _WGS84_A * (1.0 - _WGS84_E2) / (denom**3)
    d_lon = np.radians((lonlat[:, 0] - ref_lon_deg + 180.0) % 360.0 - 180.0)
    d_lat = np.radians(lonlat[:, 1] - ref_lat_deg)
    east = d_lon * n_rad * cos_p
    north = d_lat * m_rad
    return np.stack((east, north), axis=1).astype(np.float64)


def _local_enu_to_latlon_rad(
    east_north: np.ndarray, ref_lat_deg: float, ref_lon_deg: float, /
) -> tuple[np.ndarray, np.ndarray]:
    phi = math.radians(ref_lat_deg)
    lam = math.radians(ref_lon_deg)
    sin_p = math.sin(phi)
    cos_p = max(math.cos(phi), 1.0e-6)
    denom = math.sqrt(1.0 - _WGS84_E2 * sin_p * sin_p)
    n_rad = _WGS84_A / denom
    m_rad = _WGS84_A * (1.0 - _WGS84_E2) / (denom**3)
    lat = phi + east_north[:, 1] / m_rad
    lon = lam + east_north[:, 0] / (n_rad * cos_p)
    return lat, lon


# ---------------------------------------------------------------------------
# Urban scene build result and builder plan.
# ---------------------------------------------------------------------------


@final
class UrbanSceneBuildResult(StrictModule, NonTrainableState):
    """Conditioned 3D urban scene ready for SurfaceModel, SceneQuery, and EM propagation."""

    surface: SurfaceModel
    terrain_surface: SurfaceModel | None
    building_surfaces: tuple[SurfaceModel, ...]
    conditioning_evidence: tuple[MeshConditioningEvidence, ...]
    vertices: np.ndarray
    triangles: np.ndarray
    face_object_ids: np.ndarray
    face_surface_hashes: np.ndarray
    face_material_tags: tuple[str, ...] = eqx.field(static=True)
    pruned_vertex_count: int = eqx.field(static=True)
    excluded_building_count: int = eqx.field(static=True)
    included_building_ids: tuple[str, ...] = eqx.field(static=True)
    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    geospatial_transform: GeospatialTransform | None = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def to_scene_query(self, *, inside_parity_guard: bool = True) -> PreparedSceneQuery:
        """Lower the conditioned urban surface into a two-level BVH ``PreparedSceneQuery``."""
        if not isinstance(inside_parity_guard, bool):
            raise TypeError("inside_parity_guard must be a bool.")
        ray_plan = TriangleRayQueryPlan(
            self.vertices,
            self.triangles,
            entity_ids=self.face_object_ids,
            acceleration="bvh",
        )
        entry = SceneShapeEntry.from_triangle_mesh(ray_plan, is_static=True)
        return SceneQueryPlan((entry,), inside_parity_guard=inside_parity_guard).prepare()

    def to_propagation_scene(
        self,
        tx_placements: Sequence[TransceiverPlacement] = (),
        rx_placements: Sequence[TransceiverPlacement] = (),
        /,
        *,
        material_overrides: Mapping[str, RFMaterialSpec] | None = None,
        default_material: ITUMaterialName = "concrete",
        wedge_policy: WedgeExtractionPolicy | None = None,
        include_scene_query: bool = True,
        hash_config: SpatialSurfaceHashConfig | None = None,
    ) -> PropagationScene:
        """Lower the conditioned urban scene directly into Wave 4 ``PropagationScene``."""
        def_mat = parse(default_material, ITUMaterialName, "default_material")
        if not isinstance(include_scene_query, bool):
            raise TypeError("include_scene_query must be a bool.")
        materials: list[RFMaterialSpec] = []
        mat_slots: dict[str, int] = {}
        face_mat_ids = np.empty((self.triangles.shape[0],), dtype=np.int32)
        for f_idx, tag in enumerate(self.face_material_tags):
            slot = mat_slots.get(tag)
            if slot is None:
                slot = len(materials)
                mat_slots[tag] = slot
                materials.append(
                    _resolve_urban_rf_material(tag, material_overrides, def_mat)
                )
            face_mat_ids[f_idx] = slot
        scene_query = (
            self.to_scene_query(inside_parity_guard=True) if include_scene_query else None
        )
        return build_propagation_scene(
            self.vertices,
            self.triangles,
            tuple(materials),
            face_mat_ids,
            face_object_ids=self.face_object_ids,
            face_surface_hashes=self.face_surface_hashes,
            wedge_policy=wedge_policy,
            transmitters=tx_placements,
            receivers=rx_placements,
            scene_query=scene_query,
            coordinate_contract=self.coordinate_contract,
            hash_config=hash_config,
        )


def _resolve_urban_rf_material(
    tag: str,
    overrides: Mapping[str, RFMaterialSpec] | None,
    default_material: ITUMaterialName,
    /,
) -> RFMaterialSpec:
    if overrides is not None and tag in overrides:
        return overrides[tag]
    norm = _normalize_material_tag(tag, default_material)
    if overrides is not None and norm in overrides:
        return overrides[norm]
    if norm in _ITU_MATERIAL_SET:
        return builtin_itu_rf_material(parse(norm, ITUMaterialName, "material_tag"))
    base = builtin_itu_rf_material(default_material)
    return RFMaterialSpec(
        permittivity_a=base.permittivity_a,
        permittivity_b=base.permittivity_b,
        conductivity_c=base.conductivity_c,
        conductivity_d=base.conductivity_d,
        thickness_m=base.thickness_m,
        name=tag,
        provenance=f"urban-gis-default:{default_material}",
    )


def _validate_vertical_datum_admission(
    policy: UrbanSceneBuilderPolicy,
    document: UrbanSceneDocument,
    terrain_grid: QualifiedGeospatialGrid | None,
    coord_plan: CoordinateTransformPlan | None,
    /,
) -> None:
    if policy.vertical_datum_mode == "preserve":
        return
    if not policy.reject_ballpark_transforms:
        return
    doc_vd = (
        "" if document.vertical_datum is None else document.vertical_datum.strip().lower()
    )
    if coord_plan is None and doc_vd and doc_vd not in _WGS84_VERTICAL_DATUMS:
        raise ValueError(
            f"Strict vertical_datum_mode='wgs84-ellipsoidal' refuses ballpark passthrough "
            f"from document vertical_datum={document.vertical_datum!r}; supply an explicit "
            "CoordinateTransformPlan with geoid shift grids."
        )
    if terrain_grid is not None:
        t_kind = terrain_grid.contract.vertical_kind
        t_vd = (
            ""
            if terrain_grid.contract.vertical_datum is None
            else terrain_grid.contract.vertical_datum.strip().lower()
        )
        if t_kind != "ellipsoidal_height" or t_vd not in _WGS84_VERTICAL_DATUMS:
            raise ValueError(
                f"Strict vertical_datum_mode='wgs84-ellipsoidal' refuses ballpark passthrough "
                f"from terrain vertical_kind={t_kind!r} / vertical_datum={terrain_grid.contract.vertical_datum!r}; "
                "supply a terrain grid already in the target vertical datum."
            )


def _prepare_building_coords(
    buildings: Sequence[UrbanBuildingFootprint],
    document: UrbanSceneDocument,
    coord_plan: CoordinateTransformPlan | None,
    /,
) -> tuple[
    list[UrbanBuildingFootprint],
    float | None,
    float | None,
    GeospatialTransform | None,
]:
    if coord_plan is not None:
        projected, transform = _transform_building_geometry(buildings, coord_plan)
        # An arbitrary projected frame is not invertible as a local ENU tangent plane.
        return projected, None, None, transform

    if document.is_geographic_lonlat:
        all_ll = np.vstack([b.polygon_xy for b in buildings])
        ref_lon = document.reference_lon_deg
        if ref_lon is None:
            ref_lon = _mean_longitude_degrees(all_ll[:, 0])
        ref_lat = (
            float(np.mean(all_ll[:, 1]))
            if document.reference_lat_deg is None
            else document.reference_lat_deg
        )
        projected = []
        for building in buildings:
            footprint = _geographic_to_local_enu(building.polygon_xy, ref_lat, ref_lon)
            rings = [
                _geographic_to_local_enu(s.ring_xyz[:, :2], ref_lat, ref_lon)
                for s in building.semantic_surfaces
            ]
            projected.append(_project_building(building, footprint, rings))
        return projected, ref_lat, ref_lon, None

    return (
        list(buildings),
        document.reference_lat_deg,
        document.reference_lon_deg,
        None,
    )


def _transform_building_geometry(
    buildings: Sequence[UrbanBuildingFootprint], plan: CoordinateTransformPlan, /
) -> tuple[list[UrbanBuildingFootprint], GeospatialTransform]:
    arity = (
        len(plan.source_bounds)
        if plan.source_bounds is not None
        else (3 if plan.vertical_datum_mode == "wgs84-ellipsoidal" else 2)
    )
    if arity not in (2, 3):
        raise ValueError("Urban building transforms require two or three coordinates.")
    batches: list[np.ndarray] = []
    for building in buildings:
        xy = building.polygon_xy
        if arity == 3:
            if building.base_elevation_m is None:
                raise ValueError(
                    "Three-dimensional urban transforms require explicit base elevations."
                )
            batches.append(_ring_at_height(xy, building.base_elevation_m))
            if building.roof_elevation_m is not None and not building.semantic_surfaces:
                batches.append(_ring_at_height(xy, building.roof_elevation_m))
        else:
            batches.append(xy)
        batches.extend(
            surface.ring_xyz[:, :arity] for surface in building.semantic_surfaces
        )
    result = execute_coordinate_transform(plan, np.vstack(batches))
    ends = np.cumsum([batch.shape[0] for batch in batches[:-1]], dtype=np.int64)
    parts = iter(np.split(np.asarray(result.coordinates, dtype=np.float64), ends))
    projected: list[UrbanBuildingFootprint] = []
    for building in buildings:
        footprint = next(parts)
        roof = (
            next(parts)
            if arity == 3
            and building.roof_elevation_m is not None
            and not building.semantic_surfaces
            else None
        )
        rings = [next(parts) for _ in building.semantic_surfaces]
        projected.append(_project_building(building, footprint, rings, roof))
    return projected, result.transform


def _ring_at_height(xy: np.ndarray, height: float, /) -> np.ndarray:
    return np.column_stack((xy, np.full(xy.shape[0], height, dtype=np.float64)))


def _flat_height(values: np.ndarray, /) -> float:
    if not np.allclose(values, values[0], rtol=0.0, atol=1.0e-8):
        raise ValueError(
            "Urban extrusion cannot represent varying transformed elevations."
        )
    return float(values[0])


def _project_building(
    building: UrbanBuildingFootprint,
    footprint: np.ndarray,
    rings: Sequence[np.ndarray],
    roof: np.ndarray | None = None,
    /,
) -> UrbanBuildingFootprint:
    surfaces = tuple(
        UrbanSemanticSurface(
            surface.surface_id,
            surface.surface_kind,
            ring
            if ring.shape[1] == 3
            else np.column_stack((ring, surface.ring_xyz[:, 2])),
            material_tag=surface.material_tag,
        )
        for surface, ring in zip(building.semantic_surfaces, rings, strict=True)
    )
    base_z, roof_z = building.base_elevation_m, building.roof_elevation_m
    if footprint.shape[1] == 3:
        if surfaces:
            base_z = min(float(s.ring_xyz[:, 2].min()) for s in surfaces)
            roof_z = max(float(s.ring_xyz[:, 2].max()) for s in surfaces)
            if roof_z <= base_z:
                roof_z = None
        else:
            base_z = _flat_height(footprint[:, 2])
            if roof is not None:
                roof_z = _flat_height(roof[:, 2])
                if not np.allclose(roof[:, :2], footprint[:, :2], rtol=0.0, atol=1.0e-8):
                    raise ValueError(
                        "Urban extrusion cannot represent shifted roof coordinates."
                    )
    return UrbanBuildingFootprint(
        building.building_id,
        footprint[:, :2],
        height_m=building.height_m,
        levels=building.levels,
        base_elevation_m=base_z,
        roof_elevation_m=roof_z,
        wall_material_tag=building.wall_material_tag,
        roof_material_tag=building.roof_material_tag,
        ground_material_tag=building.ground_material_tag,
        semantic_surfaces=surfaces,
    )


def _compute_building_surface_hashes(
    vertices: np.ndarray,
    triangles: np.ndarray,
    ref_lat_deg: float | None,
    ref_lon_deg: float | None,
    hash_config: SpatialSurfaceHashConfig,
    /,
) -> np.ndarray:
    centroids = np.mean(vertices[triangles], axis=1)
    if ref_lat_deg is not None and ref_lon_deg is not None:
        lat, lon = _local_enu_to_latlon_rad(centroids[:, :2], ref_lat_deg, ref_lon_deg)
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


def _build_one_building_surface(
    building: UrbanBuildingFootprint,
    poly_xy: np.ndarray,
    terrain_grid: QualifiedGeospatialGrid | None,
    policy: UrbanSceneBuilderPolicy,
    coordinate_contract: SpatialCoordinateContract,
    /,
) -> tuple[SurfaceModel, MeshConditioningEvidence, int]:
    meta_base = SurfaceMetadata(
        source_id=f"building:{building.building_id}",
        source_revision=building.footprint_id[:16],
        coordinate_contract=coordinate_contract,
        provenance=("urban-gis:building-synthesis",),
    )
    if building.semantic_surfaces:
        raw_surface = _triangulate_lod2_shell(
            building.semantic_surfaces,
            policy.duplicate_vertex_tolerance_m,
            meta_base,
        )
        conditioned, evidence = condition_surface_for_wave_propagation(
            raw_surface, policy.conditioning_policy
        )
        return conditioned, evidence, 0

    pruned_xy, pruned_count = _prune_polygon_corners(
        poly_xy,
        policy.duplicate_vertex_tolerance_m,
        policy.collinear_angle_tolerance_deg,
    )
    height = building.resolved_height_m(
        policy.default_level_height_m, policy.default_building_height_m
    )
    if terrain_grid is not None:
        corner_z = _sample_terrain_grid(terrain_grid, pruned_xy)
        base_z = float(np.min(corner_z)) - policy.ground_skirt_depth_m
        top_z = float(np.max(corner_z)) + height
    else:
        base_z = 0.0 if building.base_elevation_m is None else building.base_elevation_m
        top_z = base_z + height

    n = pruned_xy.shape[0]
    cap_count = n - 2
    cell_tags = (
        (building.ground_material_tag,) * cap_count
        + (building.roof_material_tag,) * cap_count
        + (building.wall_material_tag,) * (2 * n)
    )
    meta_tagged = SurfaceMetadata(
        source_id=meta_base.source_id,
        source_revision=meta_base.source_revision,
        coordinate_contract=coordinate_contract,
        provenance=meta_base.provenance,
        cell_tags=cell_tags,
    )
    extruded = extrude_footprint_surface(pruned_xy, base_z, top_z, meta_tagged)
    conditioned, evidence = condition_surface_for_wave_propagation(
        extruded, policy.conditioning_policy
    )
    return conditioned, evidence, pruned_count


def _extract_surface_triangles(surface: SurfaceModel, /) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(surface.mesh.coordinates, dtype=np.float64)
    conn = surface.mesh.connectivity
    if not isinstance(conn, PolygonalConnectivity):
        raise RuntimeError(
            "Internal invariant failed: SurfaceModel connectivity must be PolygonalConnectivity."
        )
    tris = np.asarray(conn.cell_vertices, dtype=np.int32)[:, :3]
    return verts, tris


def _filter_by_window(
    buildings: Sequence[UrbanBuildingFootprint],
    window: UrbanBoundingWindow | None,
    document: UrbanSceneDocument,
    coord_plan: CoordinateTransformPlan | None,
    /,
) -> tuple[
    list[tuple[UrbanBuildingFootprint, np.ndarray]],
    float | None,
    float | None,
    GeospatialTransform | None,
    int,
]:
    active = list(buildings)
    excluded = 0
    if window is not None and window.coordinate_kind == "geographic":
        if not document.is_geographic_lonlat:
            raise ValueError(
                "Geographic s2_bbox_window requires a geographic lon/lat UrbanSceneDocument."
            )
        kept: list[UrbanBuildingFootprint] = []
        for b in active:
            lon = _mean_longitude_degrees(b.polygon_xy[:, 0])
            lat = float(np.mean(b.polygon_xy[:, 1]))
            if window.contains_centroid(lon, lat):
                kept.append(b)
            else:
                excluded += 1
        active = kept
    if not active:
        raise ValueError(
            "No urban buildings remain inside the configured s2_bbox_window."
        )

    projected, ref_lat, ref_lon, geo_xform = _prepare_building_coords(
        active, document, coord_plan
    )
    if window is not None and window.coordinate_kind == "projected":
        filtered_pairs: list[tuple[UrbanBuildingFootprint, np.ndarray]] = []
        for b in projected:
            poly = b.polygon_xy
            centroid = np.mean(poly, axis=0)
            if window.contains_centroid(float(centroid[0]), float(centroid[1])):
                filtered_pairs.append((b, poly))
            else:
                excluded += 1
    else:
        filtered_pairs = [(b, b.polygon_xy) for b in projected]
    if not filtered_pairs:
        raise ValueError(
            "No urban buildings remain inside the configured s2_bbox_window."
        )
    return filtered_pairs, ref_lat, ref_lon, geo_xform, excluded


def _build_synthesis_losses(
    evidences: Sequence[tuple[str, MeshConditioningEvidence]],
    excluded_count: int,
    pruned_total: int,
    /,
) -> list[AdapterLoss]:
    losses: list[AdapterLoss] = []
    for bid, ev in evidences:
        if not ev.successful:
            losses.append(
                AdapterLoss(
                    f"/building/{bid}/conditioning",
                    "import",
                    "transformed",
                    "; ".join(ev.issues) or "Building mesh conditioning reported issues.",
                    changes_interpretation=True,
                    affected_capability_ids=(_CAP_URBAN_GIS.capability_id,),
                )
            )
    if excluded_count > 0:
        losses.append(
            AdapterLoss(
                "/scene/s2_bbox_window",
                "import",
                "dropped",
                f"{excluded_count} building(s) outside s2_bbox_window were excluded.",
                changes_interpretation=False,
                affected_capability_ids=(_CAP_URBAN_GIS.capability_id,),
            )
        )
    if pruned_total > 0:
        losses.append(
            AdapterLoss(
                "/scene/corner_pruning",
                "import",
                "transformed",
                f"Pruned {pruned_total} duplicate/collinear footprint corner(s).",
                changes_interpretation=False,
                affected_capability_ids=(_CAP_URBAN_GIS.capability_id,),
            )
        )
    return losses


@final
class UrbanSceneBuilderPlan(StrictModule, NonTrainableState):
    """Immutable host plan fusing vector GIS footprints and terrain into 3D physics scenes."""

    policy: UrbanSceneBuilderPolicy = eqx.field(static=True)
    coordinate_transform: CoordinateTransformPlan | None = eqx.field(static=True)
    hash_config: SpatialSurfaceHashConfig = eqx.field(static=True)
    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        policy: UrbanSceneBuilderPolicy | None = None,
        /,
        *,
        coordinate_transform: CoordinateTransformPlan | None = None,
        hash_config: SpatialSurfaceHashConfig | None = None,
        coordinate_contract: SpatialCoordinateContract | None = None,
    ) -> None:
        if policy is not None and not isinstance(policy, UrbanSceneBuilderPolicy):
            raise TypeError("policy must be an UrbanSceneBuilderPolicy or None.")
        pol = UrbanSceneBuilderPolicy() if policy is None else policy
        if coordinate_transform is not None and not isinstance(
            coordinate_transform, CoordinateTransformPlan
        ):
            raise TypeError(
                "coordinate_transform must be a CoordinateTransformPlan or None."
            )
        if (
            coordinate_transform is not None
            and pol.reject_ballpark_transforms
            and not coordinate_transform.reject_ballpark_transforms
        ):
            raise ValueError(
                "UrbanSceneBuilderPolicy with reject_ballpark_transforms=True refuses "
                "a CoordinateTransformPlan that permits ballpark transforms."
            )
        if (
            coordinate_transform is not None
            and pol.vertical_datum_mode == "wgs84-ellipsoidal"
            and coordinate_transform.vertical_datum_mode != "wgs84-ellipsoidal"
        ):
            raise ValueError(
                "UrbanSceneBuilderPolicy vertical_datum_mode='wgs84-ellipsoidal' requires "
                "CoordinateTransformPlan.vertical_datum_mode='wgs84-ellipsoidal'."
            )
        if hash_config is not None and not isinstance(
            hash_config, SpatialSurfaceHashConfig
        ):
            raise TypeError("hash_config must be a SpatialSurfaceHashConfig or None.")
        hcfg = SpatialSurfaceHashConfig() if hash_config is None else hash_config
        if coordinate_contract is not None and not isinstance(
            coordinate_contract, SpatialCoordinateContract
        ):
            raise TypeError(
                "coordinate_contract must be a SpatialCoordinateContract or None."
            )
        contract = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        self.policy = pol
        self.coordinate_transform = coordinate_transform
        self.hash_config = hcfg
        self.coordinate_contract = contract
        self.plan_id = canonical_fingerprint(
            {
                "kind": "urban-scene-builder-plan",
                "policy": pol.policy_id,
                "coordinate_transform": (
                    None if coordinate_transform is None else coordinate_transform.plan_id
                ),
                "hash_config": hcfg.config_id,
                "coordinate_contract": contract.spatial_id,
            }
        )

    @checked
    def build(
        self,
        document: UrbanSceneDocument,
        /,
        *,
        terrain_grid: QualifiedGeospatialGrid | None = None,
    ) -> UrbanSceneBuildResult:
        """Synthesize conditioned 3D surfaces, hashes, and lowering hooks from GIS data."""
        if not document.buildings:
            raise ValueError("UrbanSceneDocument contains no buildings to synthesize.")
        if terrain_grid is not None:
            terrain_grid.contract.require_cartesian(
                self.coordinate_contract, dimensions=2
            )
        _validate_vertical_datum_admission(
            self.policy, document, terrain_grid, self.coordinate_transform
        )
        if self.coordinate_transform is not None:
            plan = self.coordinate_transform
            dimensions = 3 if plan.vertical_datum_mode == "wgs84-ellipsoidal" else 2
            plan.target.require_cartesian(self.coordinate_contract, dimensions=dimensions)
            if document.crs is not None and plan.source.horizontal_crs != document.crs:
                raise ValueError(
                    "Urban source CRS differs from the coordinate transform's source CRS."
                )
            if (
                document.vertical_datum is not None
                and plan.source.vertical_datum != document.vertical_datum
            ):
                raise ValueError(
                    "Urban source datum differs from the coordinate transform's source datum."
                )
            if terrain_grid is not None:
                plan.target.require_compatible(
                    terrain_grid.contract, dimensions=dimensions
                )

        filtered_pairs, ref_lat, ref_lon, geo_xform, excluded_count = _filter_by_window(
            document.buildings,
            self.policy.s2_bbox_window,
            document,
            self.coordinate_transform,
        )

        terrain_surf: SurfaceModel | None = None
        verts_parts: list[np.ndarray] = []
        tris_parts: list[np.ndarray] = []
        tags_all: list[str] = []
        obj_parts: list[np.ndarray] = []
        hash_parts: list[np.ndarray] = []
        v_offset = 0
        next_obj_id = 0

        if terrain_grid is not None and self.policy.include_terrain_surface:
            terrain_surf = _terrain_grid_to_surface(
                terrain_grid,
                self.policy.s2_bbox_window,
                self.policy.terrain_material_tag,
                self.coordinate_contract,
            )
            tv, tt = _extract_surface_triangles(terrain_surf)
            verts_parts.append(tv)
            tris_parts.append(tt + np.int32(v_offset))
            tags_all.extend(terrain_surf.metadata.cell_tags)
            obj_parts.append(np.full((tt.shape[0],), next_obj_id, dtype=np.int32))
            t_hash = int(
                encode_surface_class_hash(
                    SurfaceHashClass.TERRAIN, config=self.hash_config
                )
            )
            hash_parts.append(np.full((tt.shape[0],), t_hash, dtype=np.uint64))
            v_offset += tv.shape[0]
            next_obj_id += 1

        building_surfs: list[SurfaceModel] = []
        cond_pairs: list[tuple[str, MeshConditioningEvidence]] = []
        included_ids: list[str] = []
        pruned_total = 0

        for building, poly_xy in filtered_pairs:
            surf, ev, pruned = _build_one_building_surface(
                building, poly_xy, terrain_grid, self.policy, self.coordinate_contract
            )
            building_surfs.append(surf)
            cond_pairs.append((building.building_id, ev))
            included_ids.append(building.building_id)
            pruned_total += pruned
            bv, bt = _extract_surface_triangles(surf)
            verts_parts.append(bv)
            tris_parts.append(bt + np.int32(v_offset))
            tags_all.extend(
                surf.metadata.cell_tags
                if surf.metadata.cell_tags
                else (building.wall_material_tag,) * bt.shape[0]
            )
            obj_parts.append(np.full((bt.shape[0],), next_obj_id, dtype=np.int32))
            hash_parts.append(
                _compute_building_surface_hashes(
                    bv, bt, ref_lat, ref_lon, self.hash_config
                )
            )
            v_offset += bv.shape[0]
            next_obj_id += 1

        all_verts = np.vstack(verts_parts)
        all_tris = np.vstack(tris_parts)
        all_obj = np.concatenate(obj_parts)
        all_hashes = np.concatenate(hash_parts)
        all_verts.setflags(write=False)
        all_tris.setflags(write=False)
        all_obj.setflags(write=False)
        all_hashes.setflags(write=False)
        tags_tuple = tuple(tags_all)

        combined_meta = SurfaceMetadata(
            source_id=f"urban-scene:{document.document_id[:16]}",
            source_revision=self.plan_id[:16],
            coordinate_contract=self.coordinate_contract,
            provenance=("urban-gis:builder", f"policy:{self.policy.policy_id[:12]}"),
            cell_tags=tags_tuple,
        )
        combined_surface = SurfaceModel.from_triangles(
            all_verts,
            all_tris,
            combined_meta,
            repair_orientation=False,
            orient_closed_outward=False,
        )
        losses = _build_synthesis_losses(cond_pairs, excluded_count, pruned_total)
        result_id = canonical_fingerprint(
            {
                "kind": "urban-scene-build-result",
                "plan_id": self.plan_id,
                "document_id": document.document_id,
                "terrain_id": None if terrain_grid is None else terrain_grid.grid_id,
                "surface_id": combined_surface.model_id,
                "hashes": array_bytes_digest(all_hashes),
                "included_buildings": included_ids,
            }
        )
        status = AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS
        report = AdapterReport(
            status,
            f"urban-gis-{document.source_kind}",
            "phydrax-urban-3d-scene",
            source_id=document.document_id,
            target_id=result_id,
            stage="lower",
            source_profile=AdapterFormatProfile(f"urban-gis-{document.source_kind}"),
            target_profile=AdapterFormatProfile("phydrax-urban-3d-scene"),
            coordinate_mapping=(
                "WGS84 geographic footprints projected to local ENU meters"
                if (document.is_geographic_lonlat and geo_xform is None)
                else "Projected/explicit Cartesian coordinates in SI meters",
            ),
            preserved_fields=(
                "conditioned building SurfaceModel meshes",
                "terrain grounding and elevation support",
                "ITU-R P.2040 semantic material tags",
                "64-bit octahedral Morton SpatialSurfaceHash keys",
            ),
            assumptions=(
                f"default_level_height_m={self.policy.default_level_height_m}",
                f"collinear_angle_tolerance_deg={self.policy.collinear_angle_tolerance_deg}",
            ),
            losses=losses,
            requirements=(AdapterRequirement(_CAP_URBAN_GIS.semantic_id, required=True),),
            capabilities=(_CAP_URBAN_GIS, _CAP_CITYGML_SEMANTICS),
        )
        return UrbanSceneBuildResult(
            surface=combined_surface,
            terrain_surface=terrain_surf,
            building_surfaces=tuple(building_surfs),
            conditioning_evidence=tuple(ev for _, ev in cond_pairs),
            vertices=all_verts,
            triangles=all_tris,
            face_object_ids=all_obj,
            face_surface_hashes=all_hashes,
            face_material_tags=tags_tuple,
            pruned_vertex_count=pruned_total,
            excluded_building_count=excluded_count,
            included_building_ids=tuple(included_ids),
            coordinate_contract=self.coordinate_contract,
            geospatial_transform=geo_xform,
            report=report,
            result_id=result_id,
        )


# ---------------------------------------------------------------------------
# Bounded resource admission and GeoJSON / CityGML / OSM XML readers.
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
                f"Urban GIS loss count exceeds max_losses={self.max_losses}.",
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
        return DEFAULT_URBAN_GIS_LIMITS
    if not isinstance(limits, ResourceLimits):
        raise TypeError("limits must be a ResourceLimits or None.")
    return limits


def _admit_gis_source(
    source: str | os.PathLike[str] | bytes,
    trusted_root: str | os.PathLike[str] | None,
    limits: ResourceLimits,
    /,
) -> BoundedResource:
    if isinstance(source, bytes):
        try:
            return bounded_resource_from_bytes(source, limits=limits)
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
        return read_bounded_resource(target, trusted_root=root_path, limits=limits)
    except ResourceReadError as error:
        _resource_failure(error)


def _extract_geojson_ring_xy(
    ring_raw: object, owner: str, losses: _LossCollector, /
) -> np.ndarray:
    if not isinstance(ring_raw, list) or len(ring_raw) < 4 or ring_raw[0] != ring_raw[-1]:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{owner} must be a closed ring of >= 4 positions.",
        )
    coords: list[tuple[float, float]] = []
    dropped_coordinates = False
    for pt in ring_raw:
        if not isinstance(pt, list) or len(pt) < 2:
            _fail(
                AdapterStatus.MALFORMED_SOURCE, f"{owner} position must be [x, y, ...]."
            )
        x = _finite_float(pt[0], f"{owner}.x")
        y = _finite_float(pt[1], f"{owner}.y")
        coords.append((x, y))
        dropped_coordinates = dropped_coordinates or len(pt) > 2
    if dropped_coordinates:
        losses.record(
            owner,
            "GeoJSON positions contain ordinates beyond the two-dimensional footprint.",
            "dropped",
            True,
        )
    return np.asarray(coords, dtype=np.float64)


def _parse_geojson_feature(
    feature: object,
    idx: int,
    buildings: list[UrbanBuildingFootprint],
    losses: _LossCollector,
    /,
) -> None:
    if not isinstance(feature, dict) or feature.get("type") != "Feature":
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"GeoJSON feature[{idx}] must be a Feature object.",
        )
    geom = feature.get("geometry")
    if not isinstance(geom, dict):
        losses.record(
            f"/features/{idx}/geometry",
            "GeoJSON Feature with null/missing geometry was skipped.",
            "dropped",
            False,
        )
        return
    gtype = geom.get("type")
    raw_coords = geom.get("coordinates")
    raw_props = feature.get("properties")
    props: dict[str, object] = raw_props if isinstance(raw_props, dict) else {}
    raw_id = feature.get("id", props.get("id"))
    base_id = f"building_{idx}" if raw_id is None else str(raw_id)

    height = _parse_height_value(
        props.get("height", props.get("building:height", props.get("height_m")))
    )
    levels = _parse_levels_value(props.get("levels", props.get("building:levels")))
    base_z = _parse_optional_elevation(
        props.get(
            "base_elevation", props.get("min_height", props.get("base_elevation_m"))
        )
    )
    roof_z = _parse_optional_elevation(props.get("roof_elevation"))
    raw_wall_mat = props.get(
        "wall_material", props.get("building:material", props.get("material"))
    )
    wall_mat = _normalize_material_tag(
        None if raw_wall_mat is None else str(raw_wall_mat),
        "concrete",
    )
    raw_roof_mat = props.get("roof_material", props.get("roof:material"))
    roof_mat = _normalize_material_tag(
        None if raw_roof_mat is None else str(raw_roof_mat),
        "brick",
    )

    if gtype == "Polygon":
        if not isinstance(raw_coords, list) or not raw_coords:
            _fail(AdapterStatus.MALFORMED_SOURCE, f"Polygon {base_id!r} missing rings.")
        if len(raw_coords) > 1:
            losses.record(
                f"/features/{base_id}/holes",
                f"Polygon {base_id!r} interior hole ring(s) were omitted.",
                "dropped",
                True,
            )
        ring = _extract_geojson_ring_xy(raw_coords[0], f"Polygon({base_id})", losses)
        buildings.append(
            UrbanBuildingFootprint(
                base_id,
                ring,
                height_m=height,
                levels=levels,
                base_elevation_m=base_z,
                roof_elevation_m=roof_z,
                wall_material_tag=wall_mat,
                roof_material_tag=roof_mat,
            )
        )
    elif gtype == "MultiPolygon":
        if not isinstance(raw_coords, list) or not raw_coords:
            _fail(AdapterStatus.MALFORMED_SOURCE, f"MultiPolygon {base_id!r} is empty.")
        for p_idx, poly_rings in enumerate(raw_coords):
            if not isinstance(poly_rings, list) or not poly_rings:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"MultiPolygon {base_id!r} ring invalid.",
                )
            if len(poly_rings) > 1:
                losses.record(
                    f"/features/{base_id}/part_{p_idx}/holes",
                    f"MultiPolygon {base_id!r} part {p_idx} interior hole ring(s) were omitted.",
                    "dropped",
                    True,
                )
            ring = _extract_geojson_ring_xy(
                poly_rings[0], f"MultiPolygon({base_id})/{p_idx}", losses
            )
            buildings.append(
                UrbanBuildingFootprint(
                    f"{base_id}_part_{p_idx}",
                    ring,
                    height_m=height,
                    levels=levels,
                    base_elevation_m=base_z,
                    roof_elevation_m=roof_z,
                    wall_material_tag=wall_mat,
                    roof_material_tag=roof_mat,
                )
            )
    else:
        losses.record(
            f"/features/{base_id}/geometry/{gtype}",
            f"Non-polygonal GeoJSON geometry type {gtype!r} was skipped.",
            "dropped",
            False,
        )


def read_geojson_buildings(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    is_geographic_lonlat: bool = True,
    crs: str | None = "EPSG:4326",
    vertical_datum: str | None = None,
    reference_lat_deg: float | None = None,
    reference_lon_deg: float | None = None,
    require_lossless: bool = False,
) -> tuple[UrbanSceneDocument, AdapterReport]:
    """Read bounded GeoJSON building footprints into an ``UrbanSceneDocument``."""
    resolved_limits = _resolve_limits(limits)
    if not isinstance(require_lossless, bool):
        raise TypeError("require_lossless must be a bool.")
    resource = _admit_gis_source(source, trusted_root, resolved_limits)
    try:
        decoded = decode_json_resource(resource)
    except ResourceReadError as error:
        _resource_failure(error)
    payload = decoded.value
    if not isinstance(payload, dict):
        _fail(AdapterStatus.MALFORMED_SOURCE, "GeoJSON root must be a JSON object.")

    root_type = payload.get("type")
    if root_type == "FeatureCollection":
        raw_features = payload.get("features")
        if not isinstance(raw_features, list):
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                "GeoJSON FeatureCollection requires features list.",
            )
        features = raw_features
    elif root_type == "Feature":
        features = [payload]
    else:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"GeoJSON root type must be FeatureCollection or Feature; got {root_type!r}.",
        )

    buildings: list[UrbanBuildingFootprint] = []
    losses = _LossCollector(resolved_limits.max_losses, [])
    for idx, feat in enumerate(features):
        _parse_geojson_feature(feat, idx, buildings, losses)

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

    document = UrbanSceneDocument(
        buildings,
        source_kind="geojson",
        crs=crs,
        vertical_datum=vertical_datum,
        is_geographic_lonlat=is_geographic_lonlat,
        reference_lat_deg=reference_lat_deg,
        reference_lon_deg=reference_lon_deg,
        resource_manifest=accounted.manifest,
    )
    return _finalize_gis_read_report(
        document,
        "urban-gis-osm-geojson",
        "geojson",
        accounted.manifest,
        losses.items,
        require_lossless,
    )


def _local_tag(tag: str, /) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _parse_gml_ring_xyz(ring_elem: ET.Element, owner: str, /) -> np.ndarray:
    positions = [el for el in ring_elem if _local_tag(el.tag) in ("posList", "pos")]
    lists = [el for el in positions if _local_tag(el.tag) == "posList"]
    if not positions or (lists and len(positions) != 1):
        _fail(
            AdapterStatus.MALFORMED_SOURCE, f"Invalid CityGML ring positions in {owner}."
        )
    dimensions = {
        value
        for el in (ring_elem, *positions)
        if (value := el.get("srsDimension")) is not None
    }
    if len(dimensions) > 1 or not dimensions <= {"2", "3"}:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Invalid CityGML srsDimension in {owner}.")
    strides = tuple(int(value) for value in dimensions) if dimensions else (2, 3)
    try:
        rows = [[float(token) for token in (el.text or "").split()] for el in positions]
    except ValueError:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"Invalid CityGML coordinate in {owner}.")
    candidates: list[np.ndarray] = []
    for stride in strides:
        if lists:
            if len(rows[0]) % stride:
                continue
            array = np.asarray(rows[0], dtype=np.float64).reshape((-1, stride))
        else:
            if any(len(row) != stride for row in rows):
                continue
            array = np.asarray(rows, dtype=np.float64)
        if (
            array.shape[0] >= 4
            and np.all(np.isfinite(array))
            and np.array_equal(array[0], array[-1])
        ):
            candidates.append(array)
    if len(candidates) != 1:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"CityGML LinearRing {owner} must have unambiguous finite coordinates and be closed.",
        )
    ring = candidates[0]
    if ring.shape[1] == 2:
        ring = _ring_at_height(ring, 0.0)
    return ring


def _collect_citygml_bounded_by(
    bounded_el: ET.Element,
    bid: str,
    semantic_surfaces: list[UrbanSemanticSurface],
    losses: _LossCollector,
    /,
) -> np.ndarray | None:
    footprint: np.ndarray | None = None
    for surf_el in bounded_el:
        stag = _local_tag(surf_el.tag)
        if stag not in _CITYGML_SURFACE_SET:
            losses.record(
                f"/citygml/{bid}/boundedBy/{stag}",
                f"Unknown CityGML boundary surface <{stag}> was skipped.",
                "unsupported",
                True,
            )
            continue
        skind = parse(stag, CityGMLSurfaceKind, "CityGML surface")
        mat_tag = citygml_surface_to_itu_material(skind)
        for poly_idx, ring_el in enumerate(
            el for el in surf_el.iter() if _local_tag(el.tag) == "LinearRing"
        ):
            ring_xyz = _parse_gml_ring_xyz(ring_el, f"{bid}/{stag}")
            semantic_surfaces.append(
                UrbanSemanticSurface(
                    f"{bid}_{stag}_{len(semantic_surfaces)}_{poly_idx}",
                    skind,
                    ring_xyz,
                    material_tag=mat_tag,
                )
            )
            if skind == "GroundSurface" and footprint is None:
                footprint = ring_xyz[:, :2]
    return footprint


def _collect_citygml_solid(
    solid_el: ET.Element,
    bid: str,
    ctag: str,
    semantic_surfaces: list[UrbanSemanticSurface],
    /,
) -> None:
    if semantic_surfaces:
        return
    for ring_el in (el for el in solid_el.iter() if _local_tag(el.tag) == "LinearRing"):
        ring_xyz = _parse_gml_ring_xyz(ring_el, f"{bid}/{ctag}")
        normal = _newell_normal(ring_xyz)
        skind: CityGMLSurfaceKind = (
            "RoofSurface"
            if normal[2] > 0.5
            else "GroundSurface"
            if normal[2] < -0.5
            else "WallSurface"
        )
        semantic_surfaces.append(
            UrbanSemanticSurface(
                f"{bid}_{ctag}_{len(semantic_surfaces)}",
                skind,
                ring_xyz,
                material_tag=citygml_surface_to_itu_material(skind),
            )
        )


def _derive_citygml_footprint(
    semantic_surfaces: Sequence[UrbanSemanticSurface], /
) -> np.ndarray | None:
    if not semantic_surfaces:
        return None
    ground = next(
        (s for s in semantic_surfaces if s.surface_kind == "GroundSurface"), None
    )
    if ground is not None:
        return ground.ring_xyz[:, :2]
    all_xy = np.vstack([s.ring_xyz[:, :2] for s in semantic_surfaces])
    x0, y0 = float(np.min(all_xy[:, 0])), float(np.min(all_xy[:, 1]))
    x1, y1 = float(np.max(all_xy[:, 0])), float(np.max(all_xy[:, 1]))
    return np.asarray(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=np.float64)


def _extract_citygml_building(
    b_elem: ET.Element,
    index: int,
    losses: _LossCollector,
    /,
) -> UrbanBuildingFootprint | None:
    bid = (
        b_elem.get("{http://www.opengis.net/gml}id")
        or b_elem.get("{http://www.opengis.net/gml/3.2}id")
        or b_elem.get("id")
        or f"citygml_building_{index}"
    )
    measured_h: float | None = None
    storeys: int | None = None
    semantic_surfaces: list[UrbanSemanticSurface] = []
    footprint_ring: np.ndarray | None = None
    if any(_local_tag(element.tag) == "interior" for element in b_elem.iter()):
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"CityGML building {bid!r} contains an interior ring or shell outside this profile.",
        )
    solids: list[tuple[str, ET.Element]] = []

    for child in b_elem:
        ctag = _local_tag(child.tag)
        if ctag == "measuredHeight" and child.text:
            measured_h = _parse_height_value(child.text)
        elif ctag == "storeysAboveGround" and child.text:
            storeys = _parse_levels_value(child.text)
        elif ctag == "boundedBy":
            found_fp = _collect_citygml_bounded_by(child, bid, semantic_surfaces, losses)
            if footprint_ring is None and found_fp is not None:
                footprint_ring = found_fp
        elif ctag in ("lod1FootPrint", "lod0FootPrint"):
            ring_el = next(
                (el for el in child.iter() if _local_tag(el.tag) == "LinearRing"), None
            )
            if ring_el is not None:
                footprint_ring = _parse_gml_ring_xyz(ring_el, f"{bid}/{ctag}")[:, :2]
        elif ctag in ("lod1Solid", "lod2Solid"):
            solids.append((ctag, child))
        elif ctag not in (
            "name",
            "description",
            "creationDate",
            "class",
            "function",
            "usage",
        ):
            losses.record(
                f"/citygml/{bid}/{ctag}",
                f"Unsupported CityGML Building child <{ctag}> was ignored.",
                "dropped",
                False,
            )

    if not semantic_surfaces and solids:
        ctag, solid = max(solids, key=lambda pair: pair[0])
        _collect_citygml_solid(solid, bid, ctag, semantic_surfaces)

    if footprint_ring is None:
        footprint_ring = _derive_citygml_footprint(semantic_surfaces)
    if footprint_ring is None:
        losses.record(
            f"/citygml/{bid}",
            f"CityGML Building {bid!r} had neither semantic surfaces nor footprint geometry.",
            "dropped",
            True,
        )
        return None

    base_z: float | None = None
    roof_z: float | None = None
    if semantic_surfaces:
        all_z = np.concatenate([s.ring_xyz[:, 2] for s in semantic_surfaces])
        z_min, z_max = float(np.min(all_z)), float(np.max(all_z))
        if z_max > z_min:
            base_z, roof_z = z_min, z_max

    return UrbanBuildingFootprint(
        bid,
        footprint_ring,
        height_m=measured_h,
        levels=storeys,
        base_elevation_m=base_z,
        roof_elevation_m=roof_z,
        semantic_surfaces=semantic_surfaces,
    )


def read_citygml_buildings(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    is_geographic_lonlat: bool = False,
    crs: str | None = None,
    vertical_datum: str | None = None,
    require_lossless: bool = False,
) -> tuple[UrbanSceneDocument, AdapterReport]:
    """Read bounded CityGML LoD1/LoD2 XML buildings and semantic surfaces."""
    resolved_limits = _resolve_limits(limits)
    if not isinstance(require_lossless, bool):
        raise TypeError("require_lossless must be a bool.")
    resource = _admit_gis_source(source, trusted_root, resolved_limits)
    try:
        decoded = decode_xml_resource(resource)
    except ResourceReadError as error:
        _resource_failure(error)

    root = decoded.root
    declared_crs = {
        srs.strip() for el in root.iter() if (srs := el.get("srsName")) and srs.strip()
    }
    if len(declared_crs) > 1 or (
        crs is not None and declared_crs and crs not in declared_crs
    ):
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            "CityGML coordinate systems disagree; this adapter does not reproject geometry.",
        )
    inferred_crs = crs if crs is not None else next(iter(declared_crs), None)

    buildings: list[UrbanBuildingFootprint] = []
    losses = _LossCollector(resolved_limits.max_losses, [])
    b_elems = [el for el in root.iter() if _local_tag(el.tag) == "Building"]
    if not b_elems:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "CityGML document contains zero <Building> elements.",
        )
    for idx, b_el in enumerate(b_elems):
        parsed = _extract_citygml_building(b_el, idx, losses)
        if parsed is not None:
            buildings.append(parsed)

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

    document = UrbanSceneDocument(
        buildings,
        source_kind="citygml",
        crs=inferred_crs,
        vertical_datum=vertical_datum,
        is_geographic_lonlat=is_geographic_lonlat,
        resource_manifest=accounted.manifest,
    )
    return _finalize_gis_read_report(
        document,
        "citygml",
        "citygml",
        accounted.manifest,
        losses.items,
        require_lossless,
    )


def read_osm_xml_buildings(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    crs: str | None = "EPSG:4326",
    vertical_datum: str | None = None,
    reference_lat_deg: float | None = None,
    reference_lon_deg: float | None = None,
    require_lossless: bool = False,
) -> tuple[UrbanSceneDocument, AdapterReport]:
    """Read bounded OpenStreetMap ``.osm`` XML building ways into an ``UrbanSceneDocument``."""
    resolved_limits = _resolve_limits(limits)
    if not isinstance(require_lossless, bool):
        raise TypeError("require_lossless must be a bool.")
    resource = _admit_gis_source(source, trusted_root, resolved_limits)
    try:
        decoded = decode_xml_resource(resource)
    except ResourceReadError as error:
        _resource_failure(error)
    root = decoded.root
    if _local_tag(root.tag) != "osm":
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"OpenStreetMap XML root must be <osm>; got <{root.tag}>.",
        )

    nodes: dict[str, tuple[float, float]] = {}
    buildings: list[UrbanBuildingFootprint] = []
    losses = _LossCollector(resolved_limits.max_losses, [])

    ways: list[ET.Element] = []
    for child in root:
        tag = _local_tag(child.tag)
        if tag == "node":
            nid = child.get("id")
            lat_s = child.get("lat")
            lon_s = child.get("lon")
            if not nid or lat_s is None or lon_s is None or nid in nodes:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    "OSM <node> has missing or duplicate id/lat/lon.",
                )
            try:
                lat, lon = float(lat_s), float(lon_s)
            except ValueError:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Invalid OSM coordinates for node {nid!r}.",
                )
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"OSM node {nid!r} is outside longitude/latitude bounds.",
                )
            nodes[nid] = (lon, lat)
        elif tag == "way":
            ways.append(child)
        elif tag not in ("bounds", "meta", "note"):
            losses.record(
                f"/osm/{tag}",
                f"OSM XML element <{tag}> is outside the building footprint subset.",
                "dropped",
                False,
            )
    for way in ways:
        _parse_osm_way(way, nodes, buildings, losses)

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

    document = UrbanSceneDocument(
        buildings,
        source_kind="osm-xml",
        crs=crs,
        vertical_datum=vertical_datum,
        is_geographic_lonlat=True,
        reference_lat_deg=reference_lat_deg,
        reference_lon_deg=reference_lon_deg,
        resource_manifest=accounted.manifest,
    )
    return _finalize_gis_read_report(
        document,
        "urban-gis-osm-geojson",
        "osm-xml",
        accounted.manifest,
        losses.items,
        require_lossless,
    )


def _parse_osm_way(
    way_elem: ET.Element,
    nodes: Mapping[str, tuple[float, float]],
    buildings: list[UrbanBuildingFootprint],
    losses: _LossCollector,
    /,
) -> None:
    wid = way_elem.get("id") or f"way_{len(buildings)}"
    refs: list[str] = []
    tags: dict[str, str] = {}
    for child in way_elem:
        ctag = _local_tag(child.tag)
        if ctag == "nd":
            ref = child.get("ref")
            if ref is not None:
                refs.append(ref)
        elif ctag == "tag":
            k, v = child.get("k"), child.get("v")
            if k is not None and v is not None:
                tags[k] = v

    building_val = tags.get("building")
    if not building_val or building_val.strip().lower() == "no":
        return
    if len(refs) < 4 or refs[0] != refs[-1]:
        losses.record(
            f"/osm/way/{wid}",
            f"OSM building way {wid!r} is not a closed polygon ring and was skipped.",
            "dropped",
            True,
        )
        return
    coords: list[tuple[float, float]] = []
    for ref in refs[:-1]:
        pt = nodes.get(ref)
        if pt is None:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"OSM way {wid!r} references undeclared node id {ref!r}.",
            )
        coords.append(pt)
    buildings.append(
        UrbanBuildingFootprint(
            f"osm_way_{wid}",
            np.asarray(coords, dtype=np.float64),
            height_m=_parse_height_value(tags.get("height", tags.get("building:height"))),
            levels=_parse_levels_value(tags.get("building:levels")),
            base_elevation_m=_parse_optional_elevation(tags.get("min_height")),
            wall_material_tag=_normalize_material_tag(
                tags.get("building:material"), "concrete"
            ),
            roof_material_tag=_normalize_material_tag(tags.get("roof:material"), "brick"),
        )
    )


def _finalize_gis_read_report(
    document: UrbanSceneDocument,
    format_name: str,
    profile_qualifier: str,
    manifest: ResourceManifest,
    losses: Sequence[AdapterLoss],
    require_lossless: bool,
    /,
) -> tuple[UrbanSceneDocument, AdapterReport]:
    source_id = canonical_fingerprint(
        {
            "kind": f"{format_name}-source",
            "profile": profile_qualifier,
            "content_sha256": manifest.content_sha256,
            "size_bytes": manifest.size_bytes,
        }
    )
    status = AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS
    report = AdapterReport(
        status,
        format_name,
        "phydrax-urban-scene-document",
        source_id=source_id,
        target_id=document.document_id,
        stage="import",
        source_profile=AdapterFormatProfile(
            format_name, qualifiers={"profile": profile_qualifier}
        ),
        target_profile=AdapterFormatProfile("phydrax-urban-scene-document"),
        preserved_fields=(
            "building footprints and height/level attributes",
            "CityGML semantic surfaces and ITU-R P.2040 material tags",
            "CRS and vertical datum declarations",
        ),
        assumptions=("Host-only bounded read through read_bounded_resource",),
        losses=losses,
        requirements=(AdapterRequirement(_CAP_URBAN_GIS.semantic_id, required=True),),
        capabilities=(_CAP_URBAN_GIS, _CAP_CITYGML_SEMANTICS),
    )
    if require_lossless and losses:
        raise UrbanGISAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Lossless Urban GIS import requested, but unsupported features were encountered.",
            report=report,
        )
    return document, report


__all__ = [
    "CityGMLSurfaceKind",
    "DEFAULT_URBAN_GIS_LIMITS",
    "FootprintVertexDim",
    "SemanticRingVertexDim",
    "UrbanBoundingWindow",
    "UrbanBuildingFootprint",
    "UrbanGISAdapterError",
    "UrbanSceneBuildResult",
    "UrbanSceneBuilderPlan",
    "UrbanSceneBuilderPolicy",
    "UrbanSceneDocument",
    "UrbanSemanticSurface",
    "UrbanSourceKind",
    "UrbanWindowCoordinateKind",
    "citygml_surface_to_itu_material",
    "read_citygml_buildings",
    "read_geojson_buildings",
    "read_osm_xml_buildings",
]
