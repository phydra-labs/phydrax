#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the Urban Vector GIS-to-3D-Physics scene synthesis pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.electromagnetics.propagation import (
    AntennaPattern,
    PlanarAntennaArray,
    PropagationScene,
    TransceiverPlacement,
)
from phydrax.geometry._scene_query import PreparedSceneQuery, SceneQueryStatus
from phydrax.geometry._surface_hash import (
    encode_surface_class_hash,
    is_reserved_surface_hash,
    SurfaceHashClass,
)
from phydrax.geometry.surface import SurfaceModel
from phydrax.interchange import (
    AdapterStatus,
    citygml_surface_to_itu_material,
    CoordinateTransformPlan,
    format_capabilities,
    GeospatialContract,
    QualifiedGeospatialGrid,
    read_citygml_buildings,
    read_geojson_buildings,
    read_osm_xml_buildings,
    ResourceLimits,
    UrbanBoundingWindow,
    UrbanBuildingFootprint,
    UrbanGISAdapterError,
    UrbanSceneBuilderPlan,
    UrbanSceneBuilderPolicy,
    UrbanSceneDocument,
)
from phydrax.units import METER


def _make_sloped_dem_grid(
    *,
    vertical_kind: str = "local_height",
    vertical_datum: str = "local-ground",
    decreasing_y: bool = False,
) -> QualifiedGeospatialGrid:
    spatial = SpatialCoordinateContract.si()
    contract = GeospatialContract(
        spatial,
        horizontal_crs="local:cartesian",
        horizontal_kind="local_cartesian",
        horizontal_axes=("east", "north"),
        horizontal_units=(METER, METER),
        horizontal_datum="local:cartesian",
        epoch_required=False,
        vertical_kind=vertical_kind,
        vertical_positive="up",
        vertical_datum=vertical_datum,
        vertical_unit=METER,
        registration="gridline",
        longitude_seam="none",
        mask_semantics="none",
    )
    xs = np.linspace(-20.0, 60.0, 9, dtype=np.float64)
    ys = (
        np.linspace(60.0, -20.0, 9, dtype=np.float64)
        if decreasing_y
        else np.linspace(-20.0, 60.0, 9, dtype=np.float64)
    )
    xx, yy = np.meshgrid(xs, ys)
    # Sloped terrain z = 10.0 + 0.05 * x + 0.02 * y.
    zz = 10.0 + 0.05 * xx + 0.02 * yy
    return QualifiedGeospatialGrid(
        xs, ys, zz, contract, value_unit=METER, name="elevation", value_role="vertical"
    )


def test_catalog_registers_urban_gis_and_citygml() -> None:
    by_name = {cap.profile.format: cap for cap in format_capabilities()}
    assert "urban-gis-osm-geojson" in by_name
    assert by_name["urban-gis-osm-geojson"].directions == ("read",)
    assert ".geojson" in by_name["urban-gis-osm-geojson"].extensions
    assert ".osm" in by_name["urban-gis-osm-geojson"].extensions
    assert "citygml" in by_name
    assert by_name["citygml"].directions == ("read",)
    assert ".gml" in by_name["citygml"].extensions


def test_geojson_buildings_dem_grounding_corner_pruning_window_and_lowering(
    tmp_path: Path,
) -> None:
    # Building A has a redundant collinear midpoint (angle bend < 4.5 deg) and a near-duplicate corner.
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "bldg_center",
                "properties": {
                    "building:levels": 4,
                    "building:material": "concrete",
                    "roof:material": "brick",
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [0.0, 0.0],
                            [5.0, 0.05],  # ~1.1 deg bend -> pruned under 4.5 deg tol
                            [10.0, 0.0],
                            [10.0, 0.0001],  # duplicate within 1e-3 m -> pruned
                            [10.0, 8.0],
                            [0.0, 8.0],
                            [0.0, 0.0],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "id": "bldg_outside",
                "properties": {"height": "15 m"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [100.0, 100.0],
                            [110.0, 100.0],
                            [110.0, 110.0],
                            [100.0, 110.0],
                            [100.0, 100.0],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "id": "lamp_post",
                "properties": {},
                "geometry": {"type": "Point", "coordinates": [2.0, 2.0]},
            },
        ],
    }
    gj_path = tmp_path / "city.geojson"
    gj_path.write_text(json.dumps(geojson), encoding="utf-8")

    doc, read_report = read_geojson_buildings(
        gj_path,
        trusted_root=tmp_path,
        is_geographic_lonlat=False,
        crs="local:cartesian",
    )
    assert read_report.status == AdapterStatus.DECLARED_LOSS
    assert any("lamp_post" in loss.path for loss in read_report.losses)
    assert len(doc.buildings) == 2

    dem = _make_sloped_dem_grid(decreasing_y=True)
    policy = UrbanSceneBuilderPolicy(
        default_level_height_m=3.0,
        collinear_angle_tolerance_deg=4.5,
        s2_bbox_window=UrbanBoundingWindow(-10.0, -10.0, 30.0, 30.0),
        ground_skirt_depth_m=0.5,
    )
    plan = UrbanSceneBuilderPlan(policy)
    result = plan.build(doc, terrain_grid=dem)

    assert result.included_building_ids == ("bldg_center",)
    assert result.excluded_building_count == 1
    assert result.pruned_vertex_count == 2
    assert isinstance(result.surface, SurfaceModel)
    assert result.terrain_surface is not None
    assert len(result.building_surfaces) == 1
    assert len(result.conditioning_evidence) == 1
    ev = result.conditioning_evidence[0]
    assert ev.successful is True
    assert ev.open_boundary_edge_count == 0
    assert ev.nonmanifold_edge_count == 0
    assert ev.t_junction_count == 0

    # Verify exact grounding on sloped DEM z = 10 + 0.05*x + 0.02*y over [0,10] x [0,8].
    bldg_verts = np.asarray(
        result.building_surfaces[0].mesh.coordinates, dtype=np.float64
    )
    z_min_expected = 10.0 - 0.5  # min corner at (0,0) minus skirt 0.5
    z_max_expected = (10.0 + 0.05 * 10.0 + 0.02 * 8.0) + 12.0  # max corner + 4*3m
    assert float(np.min(bldg_verts[:, 2])) == pytest.approx(z_min_expected, abs=1.0e-6)
    assert float(np.max(bldg_verts[:, 2])) == pytest.approx(z_max_expected, abs=1.0e-6)

    # Verify SpatialSurfaceHash separation between TERRAIN reserved class and spatial buildings.
    terrain_mask = result.face_object_ids == 0
    bldg_mask = result.face_object_ids == 1
    terrain_hash = int(encode_surface_class_hash(SurfaceHashClass.TERRAIN))
    assert np.all(result.face_surface_hashes[terrain_mask] == np.uint64(terrain_hash))
    assert bool(
        np.all(
            np.asarray(is_reserved_surface_hash(result.face_surface_hashes[terrain_mask]))
        )
    )
    assert not bool(
        np.any(
            np.asarray(is_reserved_surface_hash(result.face_surface_hashes[bldg_mask]))
        )
    )

    # Verify lowering to PreparedSceneQuery with live ray hit on the building!
    scene_query = result.to_scene_query()
    assert isinstance(scene_query, PreparedSceneQuery)
    hit_res = scene_query.raycast(
        jnp.asarray([[-5.0, 4.0, 15.0]], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([50.0], dtype=jnp.float64),
    )
    assert int(hit_res.status[0]) == int(SceneQueryStatus.HIT)
    assert float(hit_res.distance[0]) == pytest.approx(5.0, abs=1.0e-4)

    # Verify lowering to Wave 4 PropagationScene!
    arr = PlanarAntennaArray(num_rows=1, num_cols=1, pattern=AntennaPattern("isotropic"))
    tx = TransceiverPlacement("tx0", (-8.0, 4.0, 18.0), arr)
    rx = TransceiverPlacement("rx0", (18.0, 4.0, 14.0), arr)
    prop_scene = result.to_propagation_scene((tx,), (rx,))
    assert isinstance(prop_scene, PropagationScene)
    assert prop_scene.face_count == result.triangles.shape[0]
    assert prop_scene.wedges.edge_count > 0
    assert prop_scene.scene_query is not None


def test_citygml_lod2_semantic_surfaces_map_to_itu_materials_and_condition() -> None:
    citygml_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<CityModel xmlns="http://www.opengis.net/citygml/2.0"
           xmlns:bldg="http://www.opengis.net/citygml/building/2.0"
           xmlns:gml="http://www.opengis.net/gml">
  <cityObjectMember>
    <bldg:Building gml:id="B_LOD2">
      <bldg:measuredHeight>6.0</bldg:measuredHeight>
      <bldg:boundedBy>
        <bldg:GroundSurface>
          <bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember>
            <gml:Polygon><gml:exterior><gml:LinearRing>
              <gml:posList>0 0 0 0 4 0 4 4 0 4 0 0 0 0 0</gml:posList>
            </gml:LinearRing></gml:exterior></gml:Polygon>
          </gml:surfaceMember></gml:MultiSurface></bldg:lod2MultiSurface>
        </bldg:GroundSurface>
      </bldg:boundedBy>
      <bldg:boundedBy>
        <bldg:RoofSurface>
          <bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember>
            <gml:Polygon><gml:exterior><gml:LinearRing>
              <gml:posList>0 0 6 4 0 6 4 4 6 0 4 6 0 0 6</gml:posList>
            </gml:LinearRing></gml:exterior></gml:Polygon>
          </gml:surfaceMember></gml:MultiSurface></bldg:lod2MultiSurface>
        </bldg:RoofSurface>
      </bldg:boundedBy>
      <bldg:boundedBy>
        <bldg:WallSurface>
          <bldg:lod2MultiSurface><gml:MultiSurface>
            <gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
              <gml:posList>0 0 0 4 0 0 4 0 6 0 0 6 0 0 0</gml:posList>
            </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>
            <gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
              <gml:posList>4 0 0 4 4 0 4 4 6 4 0 6 4 0 0</gml:posList>
            </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>
            <gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
              <gml:posList>4 4 0 0 4 0 0 4 6 4 4 6 4 4 0</gml:posList>
            </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>
            <gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
              <gml:posList>0 4 0 0 0 0 0 0 6 0 4 6 0 4 0</gml:posList>
            </gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>
          </gml:MultiSurface></bldg:lod2MultiSurface>
        </bldg:WallSurface>
      </bldg:boundedBy>
    </bldg:Building>
  </cityObjectMember>
</CityModel>
"""
    assert citygml_surface_to_itu_material("WallSurface") == "concrete"
    assert citygml_surface_to_itu_material("RoofSurface") == "brick"
    assert citygml_surface_to_itu_material("GroundSurface") == "medium_dry_ground"
    assert citygml_surface_to_itu_material("Window") == "glass"
    assert citygml_surface_to_itu_material("Door") == "wood"

    doc, rep = read_citygml_buildings(citygml_xml, require_lossless=True)
    assert rep.status == AdapterStatus.LOSSLESS
    assert len(doc.buildings) == 1
    assert len(doc.buildings[0].semantic_surfaces) == 6

    result = UrbanSceneBuilderPlan().build(doc)
    assert result.conditioning_evidence[0].successful is True
    assert result.conditioning_evidence[0].open_boundary_edge_count == 0
    tag_set = set(result.face_material_tags)
    assert {"concrete", "brick", "medium_dry_ground"} == tag_set
    prop_scene = result.to_propagation_scene()
    assert len(prop_scene.materials) == 3


def test_osm_xml_buildings_and_geographic_s2_window() -> None:
    osm_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="48.1350" lon="11.5820"/>
  <node id="2" lat="48.1350" lon="11.5822"/>
  <node id="3" lat="48.1352" lon="11.5822"/>
  <node id="4" lat="48.1352" lon="11.5820"/>
  <node id="5" lat="48.2000" lon="11.7000"/>
  <node id="6" lat="48.2000" lon="11.7002"/>
  <node id="7" lat="48.2002" lon="11.7002"/>
  <node id="8" lat="48.2002" lon="11.7000"/>
  <way id="101">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="building" v="yes"/>
    <tag k="building:levels" v="5"/>
    <tag k="building:material" v="brick"/>
  </way>
  <way id="102">
    <nd ref="5"/><nd ref="6"/><nd ref="7"/><nd ref="8"/><nd ref="5"/>
    <tag k="building" v="commercial"/>
    <tag k="height" v="20 m"/>
  </way>
  <way id="103">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/>
    <tag k="building" v="yes"/>
  </way>
</osm>
"""
    doc, rep = read_osm_xml_buildings(osm_xml)
    assert rep.status == AdapterStatus.DECLARED_LOSS
    assert any("way/103" in loss.path for loss in rep.losses)
    assert len(doc.buildings) == 2

    s2_win = UrbanBoundingWindow.from_s2_latlon_box(
        48.13, 11.57, 48.14, 11.59, tile_label="s2-munich-center"
    )
    policy = UrbanSceneBuilderPolicy(default_level_height_m=3.2, s2_bbox_window=s2_win)
    result = UrbanSceneBuilderPlan(policy).build(doc)
    assert result.included_building_ids == ("osm_way_101",)
    assert result.excluded_building_count == 1
    assert result.conditioning_evidence[0].successful is True
    # Check extruded height == 5 levels * 3.2 m = 16.0 m.
    b_verts = np.asarray(result.building_surfaces[0].mesh.coordinates, dtype=np.float64)
    assert float(np.max(b_verts[:, 2]) - np.min(b_verts[:, 2])) == pytest.approx(16.0)


def test_urban_gis_strict_vertical_datum_and_ballpark_refusal() -> None:
    footprint = UrbanBuildingFootprint(
        "b1", ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)), height_m=10.0
    )
    ortho_doc = UrbanSceneDocument(
        (footprint,),
        crs="EPSG:32632",
        vertical_datum="EGM96",
        is_geographic_lonlat=False,
    )
    strict_policy = UrbanSceneBuilderPolicy(
        vertical_datum_mode="wgs84-ellipsoidal",
        reject_ballpark_transforms=True,
    )
    with pytest.raises(ValueError, match="wgs84-ellipsoidal"):
        UrbanSceneBuilderPlan(strict_policy).build(ortho_doc)

    # Orthometric DEM grid also refused under strict wgs84-ellipsoidal mode.
    ortho_dem = _make_sloped_dem_grid(
        vertical_kind="orthometric_height", vertical_datum="NAVD88"
    )
    local_doc = UrbanSceneDocument((footprint,), is_geographic_lonlat=False)
    with pytest.raises(ValueError, match="wgs84-ellipsoidal"):
        UrbanSceneBuilderPlan(strict_policy).build(local_doc, terrain_grid=ortho_dem)

    # CoordinateTransformPlan permitting ballpark transforms is refused by strict UrbanSceneBuilderPlan.
    spatial = SpatialCoordinateContract.si()
    src = GeospatialContract.local_cartesian(spatial, vertical_datum="NAVD88")
    dst = GeospatialContract(
        spatial,
        horizontal_crs="EPSG:32632",
        horizontal_kind="projected",
        horizontal_axes=("east", "north"),
        horizontal_units=(METER, METER),
        horizontal_datum="WGS84",
        epoch_required=False,
        vertical_kind="ellipsoidal_height",
        vertical_positive="up",
        vertical_datum="WGS84",
        vertical_unit=METER,
        registration="gridline",
        longitude_seam="none",
        mask_semantics="none",
    )
    ballpark_plan = CoordinateTransformPlan(
        src,
        dst,
        "+proj=pipeline +step +proj=noop",
        expected_pyproj_version="3.7.0",
        expected_proj_version="9.4.0",
        expected_resource_sha256={"proj.db": "0" * 64},
        reject_ballpark_transforms=False,
        vertical_datum_mode="wgs84-ellipsoidal",
    )
    with pytest.raises(ValueError, match="ballpark"):
        UrbanSceneBuilderPlan(strict_policy, coordinate_transform=ballpark_plan)

    # CoordinateTransformPlan itself refuses strict wgs84-ellipsoidal without geoid shift.
    with pytest.raises(ValueError, match="vgridshift"):
        CoordinateTransformPlan(
            src,
            dst,
            "+proj=pipeline +step +proj=noop",
            expected_pyproj_version="3.7.0",
            expected_proj_version="9.4.0",
            expected_resource_sha256={"proj.db": "0" * 64},
            reject_ballpark_transforms=True,
            vertical_datum_mode="wgs84-ellipsoidal",
        )


def test_live_urban_coordinate_plan_transforms_building_elevations() -> None:
    pyproj = pytest.importorskip("pyproj")
    spatial = SpatialCoordinateContract.si()
    source = GeospatialContract.local_cartesian(spatial, vertical_datum="EGM96")
    target = GeospatialContract(
        spatial,
        horizontal_crs=source.horizontal_crs,
        horizontal_kind="local_cartesian",
        horizontal_axes=("east", "north"),
        horizontal_units=(METER, METER),
        horizontal_datum=source.horizontal_datum,
        epoch_required=False,
        vertical_kind="ellipsoidal_height",
        vertical_positive="up",
        vertical_datum="WGS84",
        vertical_unit=METER,
        longitude_seam="none",
    )
    database = Path(pyproj.datadir.get_data_dir()) / "proj.db"
    transform = CoordinateTransformPlan(
        source,
        target,
        "+proj=pipeline +step +proj=affine +xoff=3 +zoff=20",
        vertical_datum_mode="wgs84-ellipsoidal",
        expected_pyproj_version=pyproj.__version__,
        expected_proj_version=pyproj.proj_version_str,
        expected_resource_sha256={
            "proj.db": hashlib.sha256(database.read_bytes()).hexdigest()
        },
    )
    footprint = UrbanBuildingFootprint(
        "building",
        ((0, 0), (10, 0), (10, 10), (0, 10)),
        base_elevation_m=10,
        roof_elevation_m=15,
    )
    doc = UrbanSceneDocument(
        (footprint,), crs=source.horizontal_crs, vertical_datum="EGM96"
    )
    builder = UrbanSceneBuilderPlan(
        UrbanSceneBuilderPolicy(vertical_datum_mode="wgs84-ellipsoidal"),
        coordinate_transform=transform,
    )
    result = builder.build(doc)
    np.testing.assert_allclose(np.min(result.vertices, axis=0), [3, 0, 30])
    np.testing.assert_allclose(np.max(result.vertices, axis=0), [13, 10, 35])
    with pytest.raises(
        ValueError, match="terrain grid already in the target vertical datum"
    ):
        builder.build(
            doc,
            terrain_grid=_make_sloped_dem_grid(
                vertical_kind="orthometric_height", vertical_datum="EGM96"
            ),
        )


def test_urban_gis_security_xxe_path_traversal_and_limits(tmp_path: Path) -> None:
    trusted = tmp_path / "gis_root"
    outside = tmp_path / "outside"
    trusted.mkdir()
    outside.mkdir()
    secret = outside / "secret.geojson"
    secret.write_text('{"type": "FeatureCollection", "features": []}', encoding="utf-8")

    with pytest.raises(UrbanGISAdapterError) as err_trav:
        read_geojson_buildings(secret, trusted_root=trusted)
    assert err_trav.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    xxe_citygml = b"""<?xml version="1.0"?>
<!DOCTYPE CityModel [<!ENTITY x SYSTEM "file:///etc/passwd">]>
<CityModel><Building/></CityModel>
"""
    with pytest.raises(UrbanGISAdapterError) as err_xxe:
        read_citygml_buildings(xxe_citygml)
    assert err_xxe.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    with pytest.raises(UrbanGISAdapterError):
        read_osm_xml_buildings(
            b"<osm></osm>",
            limits=ResourceLimits(
                max_bytes=4, max_depth=8, max_nodes=8, max_attributes=8, max_losses=8
            ),
        )


def test_osm_building_way_can_precede_nodes_and_cross_antimeridian() -> None:
    source = b"""<osm version="0.6">
      <way id="8">
        <nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
        <tag k="building" v="yes"/>
      </way>
      <node id="1" lon="179.999" lat="0.001"/>
      <node id="2" lon="-179.999" lat="0.001"/>
      <node id="3" lon="-179.999" lat="0.002"/>
      <node id="4" lon="179.999" lat="0.002"/>
    </osm>"""
    doc, _ = read_osm_xml_buildings(source, require_lossless=True)
    window = UrbanBoundingWindow.from_s2_latlon_box(0.0, 179.9, 0.01, -179.9)
    result = UrbanSceneBuilderPlan(UrbanSceneBuilderPolicy(s2_bbox_window=window)).build(
        doc
    )
    assert np.ptp(result.vertices[:, 0]) == pytest.approx(222.639, abs=0.001)
    with pytest.raises(UrbanGISAdapterError, match="duplicate id"):
        read_osm_xml_buildings(source.replace(b'id="4" lon', b'id="1" lon'))
