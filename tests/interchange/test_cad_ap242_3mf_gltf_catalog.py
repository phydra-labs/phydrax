#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for STEP AP242 advanced features, 3MF reader/assembly, and native glTF 2.0 / GLB."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep._model import BRepModel
from phydrax.geometry.brep._patches import (
    BSplineSurfacePatch,
    CylinderPatch,
    OffsetSurface,
    PlanePatch,
)
from phydrax.geometry.surface import (
    export_gltf_scene,
    export_surface,
    export_three_mf_assembly,
    GltfMaterial,
    GltfSceneNode,
    import_surface,
    import_three_mf_assembly,
    PortableSurfaceField,
    SurfaceDataCorruptionError,
    SurfaceExportPolicy,
    SurfaceFieldAssociation,
    SurfaceFileFormat,
    SurfaceImportPolicy,
    SurfaceLossyOperationError,
    SurfaceMetadata,
    SurfaceModel,
    SurfaceResourceLimitError,
    SurfaceUnsupportedFormatError,
    ThreeMfObject,
)
from phydrax.interchange._cad import CadImportPolicy, CadInterchangeError
from phydrax.interchange._cad_io import decompress_step_payload, read_cad
from phydrax.interchange._healing import BRepHealingPolicy
from phydrax.interchange._step import (
    decode_step_bytes,
    decode_step_tessellated_bytes,
    read_step,
    read_step_tessellated,
    STEP_ENTITY_COVERAGE,
    write_step,
    write_step_tessellated,
)
from phydrax.interchange._step_metadata import (
    StepEntityLabels,
    StepEntityMetadata,
    StepMaterialAssignment,
    StepPropertyAssignment,
)
from phydrax.units import METER, MILLIMETER


_SI = SpatialCoordinateContract.si()
_CAD_POLICY = CadImportPolicy(_SI)


def _unit_tet(
    *,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    source_id: str = "tet-fixture",
    cell_tags: tuple[str, ...] = (),
    unit_contract: SpatialCoordinateContract = _SI,
) -> SurfaceModel:
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    ) + np.asarray(offset, dtype=np.float64)
    tris = np.asarray(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32)
    meta = SurfaceMetadata(
        source_id=source_id,
        source_revision="rev-1",
        coordinate_contract=unit_contract,
        provenance=("unit-test",),
        cell_tags=cell_tags,
    )
    return SurfaceModel.from_triangles(pts, tris, meta)


def _open_quad_surface() -> SurfaceModel:
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=np.float64,
    )
    tris = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    meta = SurfaceMetadata(
        source_id="open-quad",
        source_revision="rev-1",
        coordinate_contract=_SI,
        provenance=("unit-test",),
        cell_tags=("tri_a", "tri_b"),
    )
    return SurfaceModel.from_triangles(pts, tris, meta)


def _step_offset_plane_fixture(distance: float, /) -> bytes:
    z = f"{distance:.17g}"
    if "." not in z and "e" not in z.lower():
        z += "."
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('offset plane fixture'),'2;1');
FILE_NAME('offset-plane.step','1970-01-01T00:00:00',(''),(''),'fixture','test','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-9),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#6=DIRECTION('',(0.,0.,1.));
#7=DIRECTION('',(1.,0.,0.));
#8=AXIS2_PLACEMENT_3D('',#10,#6,#7);
#9=PLANE('',#8);
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=OFFSET_SURFACE('',#9,{z},.F.);
#20=CARTESIAN_POINT('',(0.,0.,{z}));
#21=CARTESIAN_POINT('',(1.,0.,{z}));
#22=CARTESIAN_POINT('',(1.,1.,{z}));
#23=CARTESIAN_POINT('',(0.,1.,{z}));
#30=DIRECTION('',(1.,0.,0.));
#31=DIRECTION('',(0.,1.,0.));
#32=DIRECTION('',(-1.,0.,0.));
#33=DIRECTION('',(0.,-1.,0.));
#34=VECTOR('',#30,1.);
#35=VECTOR('',#31,1.);
#36=VECTOR('',#32,1.);
#37=VECTOR('',#33,1.);
#38=LINE('',#20,#34);
#39=LINE('',#21,#35);
#40=LINE('',#22,#36);
#41=LINE('',#23,#37);
#42=VERTEX_POINT('',#20);
#43=VERTEX_POINT('',#21);
#44=VERTEX_POINT('',#22);
#45=VERTEX_POINT('',#23);
#46=EDGE_CURVE('',#42,#43,#38,.T.);
#47=EDGE_CURVE('',#43,#44,#39,.T.);
#48=EDGE_CURVE('',#44,#45,#40,.T.);
#49=EDGE_CURVE('',#45,#42,#41,.T.);
#60=ORIENTED_EDGE('',*,*,#46,.T.);
#61=ORIENTED_EDGE('',*,*,#47,.T.);
#62=ORIENTED_EDGE('',*,*,#48,.T.);
#63=ORIENTED_EDGE('',*,*,#49,.T.);
#70=EDGE_LOOP('',(#60,#61,#62,#63));
#71=FACE_OUTER_BOUND('',#70,.T.);
#72=ADVANCED_FACE('',(#71),#11,.T.);
#73=OPEN_SHELL('',(#72));
#74=SHELL_BASED_SURFACE_MODEL('',(#73));
#75=SHAPE_REPRESENTATION('',(#74),#1);
ENDSEC;
END-ISO-10303-21;
""".encode("ascii")


def _step_offset_cylinder_fixture(radius: float, offset: float, /) -> bytes:
    effective_r = radius + offset
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('offset cylinder fixture'),'2;1');
FILE_NAME('offset-cyl.step','1970-01-01T00:00:00',(''),(''),'fixture','test','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-9),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#6=DIRECTION('',(0.,0.,1.));
#7=DIRECTION('',(1.,0.,0.));
#8=CARTESIAN_POINT('',(0.,0.,0.));
#9=CARTESIAN_POINT('',(0.,0.,1.));
#10=AXIS2_PLACEMENT_3D('',#8,#6,#7);
#11=AXIS2_PLACEMENT_3D('',#9,#6,#7);
#12=CYLINDRICAL_SURFACE('',#10,{radius!r});
#13=OFFSET_SURFACE('',#12,{offset!r},.F.);
#14=CIRCLE('',#10,{effective_r!r});
#15=CIRCLE('',#11,{effective_r!r});
#16=CARTESIAN_POINT('',({effective_r!r},0.,0.));
#17=CARTESIAN_POINT('',(0.,{effective_r!r},0.));
#18=CARTESIAN_POINT('',(0.,{effective_r!r},1.));
#19=CARTESIAN_POINT('',({effective_r!r},0.,1.));
#20=VECTOR('',#6,1.);
#21=LINE('',#17,#20);
#22=LINE('',#16,#20);
#23=VERTEX_POINT('',#16);
#24=VERTEX_POINT('',#17);
#25=VERTEX_POINT('',#18);
#26=VERTEX_POINT('',#19);
#27=EDGE_CURVE('',#23,#24,#14,.T.);
#28=EDGE_CURVE('',#24,#25,#21,.T.);
#29=EDGE_CURVE('',#26,#25,#15,.T.);
#30=EDGE_CURVE('',#23,#26,#22,.T.);
#31=ORIENTED_EDGE('',*,*,#27,.T.);
#32=ORIENTED_EDGE('',*,*,#28,.T.);
#33=ORIENTED_EDGE('',*,*,#29,.F.);
#34=ORIENTED_EDGE('',*,*,#30,.F.);
#35=EDGE_LOOP('',(#31,#32,#33,#34));
#36=FACE_OUTER_BOUND('',#35,.T.);
#37=ADVANCED_FACE('',(#36),#13,.T.);
#38=OPEN_SHELL('',(#37));
#39=SHELL_BASED_SURFACE_MODEL('',(#38));
#40=SHAPE_REPRESENTATION('',(#39),#1);
ENDSEC;
END-ISO-10303-21;
""".encode("ascii")


def _step_offset_bspline_fixture(distance: float, /) -> bytes:
    z = f"{distance:.17g}"
    if "." not in z and "e" not in z.lower():
        z += "."
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('offset bspline fixture'),'2;1');
FILE_NAME('offset-bspline.step','1970-01-01T00:00:00',(''),(''),'fixture','test','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#2)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#4,#5)) REPRESENTATION_CONTEXT('',''));
#2=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#3,'distance_accuracy_value','accuracy');
#3=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#4=(PLANE_ANGLE_UNIT() NAMED_UNIT(*) SI_UNIT($,.RADIAN.));
#5=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#6=(GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D',''));
#90=CARTESIAN_POINT('',(0.,0.,0.));
#91=CARTESIAN_POINT('',(0.,1.,0.));
#92=CARTESIAN_POINT('',(1.,0.,0.));
#93=CARTESIAN_POINT('',(1.,1.,0.));
#9=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#90,#91),(#92,#93)),.UNSPECIFIED.,.F.,.F.,.F.,(2,2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.);
#11=OFFSET_SURFACE('',#9,{z},.F.);
#20=CARTESIAN_POINT('',(0.,0.,{z}));
#21=CARTESIAN_POINT('',(1.,0.,{z}));
#22=CARTESIAN_POINT('',(1.,1.,{z}));
#23=CARTESIAN_POINT('',(0.,1.,{z}));
#30=DIRECTION('',(1.,0.,0.));
#31=DIRECTION('',(0.,1.,0.));
#32=DIRECTION('',(-1.,0.,0.));
#33=DIRECTION('',(0.,-1.,0.));
#34=VECTOR('',#30,1.);
#35=VECTOR('',#31,1.);
#36=VECTOR('',#32,1.);
#37=VECTOR('',#33,1.);
#38=LINE('',#20,#34);
#39=LINE('',#21,#35);
#40=LINE('',#22,#36);
#41=LINE('',#23,#37);
#100=CARTESIAN_POINT('',(0.,0.));
#101=CARTESIAN_POINT('',(1.,0.));
#102=CARTESIAN_POINT('',(1.,1.));
#103=CARTESIAN_POINT('',(0.,1.));
#104=DIRECTION('',(1.,0.));
#105=DIRECTION('',(0.,1.));
#106=DIRECTION('',(-1.,0.));
#107=DIRECTION('',(0.,-1.));
#108=VECTOR('',#104,1.);
#109=VECTOR('',#105,1.);
#110=VECTOR('',#106,1.);
#111=VECTOR('',#107,1.);
#112=LINE('',#100,#108);
#113=LINE('',#101,#109);
#114=LINE('',#102,#110);
#115=LINE('',#103,#111);
#116=DEFINITIONAL_REPRESENTATION('',(#112),#6);
#117=DEFINITIONAL_REPRESENTATION('',(#113),#6);
#118=DEFINITIONAL_REPRESENTATION('',(#114),#6);
#119=DEFINITIONAL_REPRESENTATION('',(#115),#6);
#120=PCURVE('',#11,#116);
#121=PCURVE('',#11,#117);
#122=PCURVE('',#11,#118);
#123=PCURVE('',#11,#119);
#124=SURFACE_CURVE('',#38,(#120),.CURVE_3D.);
#125=SURFACE_CURVE('',#39,(#121),.CURVE_3D.);
#126=SURFACE_CURVE('',#40,(#122),.CURVE_3D.);
#127=SURFACE_CURVE('',#41,(#123),.CURVE_3D.);
#42=VERTEX_POINT('',#20);
#43=VERTEX_POINT('',#21);
#44=VERTEX_POINT('',#22);
#45=VERTEX_POINT('',#23);
#46=EDGE_CURVE('',#42,#43,#124,.T.);
#47=EDGE_CURVE('',#43,#44,#125,.T.);
#48=EDGE_CURVE('',#44,#45,#126,.T.);
#49=EDGE_CURVE('',#45,#42,#127,.T.);
#60=ORIENTED_EDGE('',*,*,#46,.T.);
#61=ORIENTED_EDGE('',*,*,#47,.T.);
#62=ORIENTED_EDGE('',*,*,#48,.T.);
#63=ORIENTED_EDGE('',*,*,#49,.T.);
#70=EDGE_LOOP('',(#60,#61,#62,#63));
#71=FACE_OUTER_BOUND('',#70,.T.);
#72=ADVANCED_FACE('',(#71),#11,.T.);
#73=OPEN_SHELL('',(#72));
#74=SHELL_BASED_SURFACE_MODEL('',(#73));
#75=SHAPE_REPRESENTATION('',(#74),#1);
ENDSEC;
END-ISO-10303-21;
""".encode("ascii")


# ---------------------------------------------------------------------------
# 1. STEP AP242: OFFSET_SURFACE, .stpz, Materials/Properties, Tessellated
# ---------------------------------------------------------------------------


def test_step_entity_coverage_includes_ap242_entities() -> None:
    required = {
        "OFFSET_SURFACE",
        "MATERIAL_DESIGNATION",
        "PROPERTY_DEFINITION",
        "PROPERTY_DEFINITION_REPRESENTATION",
        "REPRESENTATION",
        "MEASURE_REPRESENTATION_ITEM",
        "DESCRIPTIVE_REPRESENTATION_ITEM",
        "GENERAL_PROPERTY",
        "GENERAL_PROPERTY_ASSOCIATION",
        "TESSELLATED_SHAPE_REPRESENTATION",
        "TESSELLATED_SOLID",
        "TESSELLATED_SHELL",
        "TRIANGULATED_FACE",
        "COORDINATES_LIST",
        "CARTESIAN_POINT_LIST_3D",
    }
    assert required <= set(STEP_ENTITY_COVERAGE)


@pytest.mark.parametrize("distance", (0.25, -0.5), ids=("positive", "negative"))
def test_step_offset_surface_plane_cylinder_bspline_and_nested_roundtrip(
    tmp_path: Path, distance: float
) -> None:
    # 1. Plane basis with positive and negative offset.
    plane_imp = decode_step_bytes(_step_offset_plane_fixture(distance), _CAD_POLICY)
    assert isinstance(plane_imp.model.patches[0], OffsetSurface)
    assert isinstance(plane_imp.model.patches[0].base, PlanePatch)
    assert float(plane_imp.model.patches[0].distance) == pytest.approx(distance)
    plane_path = tmp_path / f"offset-plane-{distance}.step"
    write_step(plane_imp.model, plane_path, schema="AP242")
    assert b"OFFSET_SURFACE" in plane_path.read_bytes()
    plane_rt = read_step(plane_path, _CAD_POLICY, trusted_root=tmp_path)
    assert isinstance(plane_rt.model.patches[0], OffsetSurface)
    assert float(plane_rt.model.patches[0].distance) == pytest.approx(distance)

    # 2. Cylinder basis with positive and negative offset (explicit CYLINDRICAL_SURFACE + OFFSET_SURFACE).
    cyl_healing = BRepHealingPolicy(
        recover_general_pcurves=True, max_healing_tolerance=1.0e-4
    )
    cyl_policy = CadImportPolicy(_SI, healing_policy=cyl_healing)
    cyl_imp = decode_step_bytes(_step_offset_cylinder_fixture(2.0, distance), cyl_policy)
    assert isinstance(cyl_imp.model.patches[0], OffsetSurface)
    assert isinstance(cyl_imp.model.patches[0].base, CylinderPatch)
    assert float(cyl_imp.model.patches[0].distance) == pytest.approx(distance)
    cyl_path = tmp_path / f"offset-cyl-{distance}.step"
    write_step(cyl_imp.model, cyl_path, schema="AP242")
    cyl_raw = cyl_path.read_bytes()
    assert b"CYLINDRICAL_SURFACE" in cyl_raw
    assert b"OFFSET_SURFACE" in cyl_raw
    cyl_rt = read_step(cyl_path, cyl_policy, trusted_root=tmp_path)
    assert isinstance(cyl_rt.model.patches[0], OffsetSurface)
    assert isinstance(cyl_rt.model.patches[0].base, CylinderPatch)
    assert float(cyl_rt.model.patches[0].distance) == pytest.approx(distance)

    # 3. B-spline basis with positive and negative offset (B_SPLINE_SURFACE_WITH_KNOTS + OFFSET_SURFACE).
    bs_policy = CadImportPolicy(
        _SI,
        healing_policy=BRepHealingPolicy(
            recover_general_pcurves=True, max_healing_tolerance=2.0e-2
        ),
    )
    bs_imp = decode_step_bytes(_step_offset_bspline_fixture(distance), bs_policy)
    assert isinstance(bs_imp.model.patches[0], OffsetSurface)
    assert isinstance(bs_imp.model.patches[0].base, BSplineSurfacePatch)
    assert float(bs_imp.model.patches[0].distance) == pytest.approx(distance)
    bs_path = tmp_path / f"offset-bspline-{distance}.step"
    write_step(bs_imp.model, bs_path, schema="AP242")
    bs_raw = bs_path.read_bytes()
    assert b"B_SPLINE_SURFACE_WITH_KNOTS" in bs_raw
    assert b"OFFSET_SURFACE" in bs_raw
    bs_rt = read_step(bs_path, bs_policy, trusted_root=tmp_path)
    assert isinstance(bs_rt.model.patches[0], OffsetSurface)
    assert isinstance(bs_rt.model.patches[0].base, BSplineSurfacePatch)
    assert float(bs_rt.model.patches[0].distance) == pytest.approx(distance)
    sample_uv = np.asarray(((0.2, 0.3), (0.5, 0.5), (0.8, 0.7)), dtype=np.float64)
    expected_pts = np.column_stack((sample_uv, np.full((3,), distance, dtype=np.float64)))
    np.testing.assert_allclose(
        np.asarray(
            bs_rt.model.patches[0].evaluate(jnp.asarray(sample_uv, dtype=jnp.float64)),
            dtype=np.float64,
        ),
        expected_pts,
        atol=1e-14,
    )

    # 4. Deep nested OFFSET_SURFACE chain (depth 32, iterative encode & decode).
    nested_depth = 32
    step_d = distance / nested_depth
    nested_patch: OffsetSurface = OffsetSurface(plane_imp.model.patches[0].base, step_d)
    for _ in range(nested_depth - 1):
        nested_patch = OffsetSurface(nested_patch, step_d)
    nested_model = BRepModel(
        geometry=plane_imp.model.geometry,
        patches=(nested_patch,),
        parameter_bounds=np.asarray(plane_imp.model.parameter_bounds),
        orientation=np.asarray(plane_imp.model.orientation),
        physical_tags=plane_imp.model.physical_tags,
        coordinate_contract=_SI,
        report=plane_imp.model.report,
        trim_domains=plane_imp.model.trim_domains,
    )
    nested_path = tmp_path / f"offset-nested-{distance}.step"
    write_step(nested_model, nested_path, schema="AP242")
    nested_rt = read_step(nested_path, _CAD_POLICY, trusted_root=tmp_path)
    cursor: object = nested_rt.model.patches[0]
    depth = 0
    total_offset = 0.0
    while isinstance(cursor, OffsetSurface):
        depth += 1
        total_offset += float(cursor.distance)
        cursor = cursor.base
    assert depth == nested_depth
    assert isinstance(cursor, PlanePatch)
    assert total_offset == pytest.approx(distance)


def test_stpz_compressed_step_roundtrip_determinism_and_gzip_bomb_refusal(
    tmp_path: Path,
) -> None:
    model = phx.geometry.brep.brep_box(
        (0.0, 0.0, 0.0), (1.0, 2.0, 3.0), coordinate_contract=_SI
    )
    stpz_a = tmp_path / "box-a.stpz"
    stpz_b = tmp_path / "box-b.stpz"
    res_a = write_step(model, stpz_a, schema="AP242")
    res_b = write_step(model, stpz_b, schema="AP242")
    bytes_a = stpz_a.read_bytes()
    bytes_b = stpz_b.read_bytes()
    assert bytes_a.startswith(b"\x1f\x8b")
    assert bytes_a == bytes_b  # Deterministic gzip (mtime=0, compresslevel=9)
    assert res_a.report.valid and res_b.report.valid

    # Explicit compressed=True on .step path also writes gzip.
    explicit_gz = tmp_path / "explicit.step"
    write_step(model, explicit_gz, schema="AP242", compressed=True)
    assert explicit_gz.read_bytes() == bytes_a

    # Read back via read_step, decode_step_bytes, and read_cad.
    from_file = read_step(stpz_a, _CAD_POLICY, trusted_root=tmp_path)
    from_bytes = decode_step_bytes(bytes_a, _CAD_POLICY)
    from_cad = read_cad(stpz_a, _CAD_POLICY, trusted_root=tmp_path)
    expected_digest = hashlib.sha256(bytes_a).hexdigest()
    assert from_file.source_digest == expected_digest
    assert from_bytes.source_digest == expected_digest
    assert from_cad.source_digest == expected_digest
    assert from_file.result_id == from_bytes.result_id == from_cad.result_id
    assert from_file.model.topology.num_faces == 6

    # Gzip bomb refusal (bounded streaming decompression).
    bomb_payload = gzip.compress(b"A" * 200_000, compresslevel=9)
    assert len(bomb_payload) < 2048
    with pytest.raises(CadInterchangeError) as exc_limit:
        decompress_step_payload(bomb_payload, maximum_bytes=4096)
    assert exc_limit.value.refusal.reason == "limit"

    # Corrupt gzip stream refusal.
    with pytest.raises(CadInterchangeError) as exc_bad:
        decode_step_bytes(b"\x1f\x8b\x08\x00corrupt-stream", _CAD_POLICY)
    assert exc_bad.value.refusal.reason == "malformed"


def test_step_material_density_and_property_assignments_roundtrip(tmp_path: Path) -> None:
    model = phx.geometry.brep.brep_box(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_SI
    )
    solid_id = model.solid_ids[0]
    face_id = model.face_ids[0]

    # Empty materials/properties preserves backwards-compatible metadata_id.
    rows = (StepEntityLabels(face_id, names=("top_face",), layers=("L1",)),)
    meta_plain = StepEntityMetadata(model, rows)
    meta_empty_extra = StepEntityMetadata(model, rows, materials=(), properties=())
    assert meta_plain.metadata_id == meta_empty_extra.metadata_id

    material = StepMaterialAssignment(
        solid_id,
        "Aluminum 6061-T6",
        density_si=2700.0,
        properties=(
            ("temper", "T6", None),
            ("youngs_modulus", 68.9e9, "Pa"),
        ),
    )
    prop_num = StepPropertyAssignment(face_id, "roughness_ra", 1.6, "um")
    prop_str = StepPropertyAssignment(solid_id, "part_number", "PN-42-A")
    meta_full = StepEntityMetadata(
        model,
        rows,
        materials=(material,),
        properties=(prop_num, prop_str),
    )
    assert meta_full.metadata_id != meta_plain.metadata_id

    step_path = tmp_path / "box-material.step"
    exported = write_step(model, step_path, schema="AP242", metadata=meta_full)
    text = step_path.read_text(encoding="ascii")
    for entity_name in (
        "MATERIAL_DESIGNATION",
        "PROPERTY_DEFINITION",
        "PROPERTY_DEFINITION_REPRESENTATION",
        "MEASURE_REPRESENTATION_ITEM",
        "DESCRIPTIVE_REPRESENTATION_ITEM",
        "GENERAL_PROPERTY",
        "GENERAL_PROPERTY_ASSOCIATION",
    ):
        assert entity_name in text
    assert exported.report.valid

    restored = read_step(step_path, _CAD_POLICY, trusted_root=tmp_path)
    assert restored.report.valid
    assert not any(
        loss.path == "geometry.ignored-step-entities" for loss in restored.report.losses
    )
    rm = restored.entity_metadata
    assert rm is not None
    assert len(rm.materials) == 1
    rmat = rm.materials[0]
    assert rmat.entity.kind == "solid" and rmat.entity.index == 0
    assert rmat.material_name == "Aluminum 6061-T6"
    assert rmat.density_si == pytest.approx(2700.0)
    assert ("temper", "T6", None) in rmat.properties
    assert ("youngs_modulus", 68.9e9, "Pa") in rmat.properties

    props_by_name = {p.name: p for p in rm.properties}
    assert props_by_name["roughness_ra"].value == pytest.approx(1.6)
    assert props_by_name["roughness_ra"].unit_symbol == "um"
    assert props_by_name["roughness_ra"].entity.kind == "face"
    assert props_by_name["part_number"].value == "PN-42-A"
    assert props_by_name["part_number"].unit_symbol is None

    # Verify g/cm^3 mass-density unit scaling to SI kg/m^3 on an external AP242 fixture.
    base_step = tmp_path / "base.step"
    write_step(model, base_step, schema="AP242")
    raw = base_step.read_text(encoding="ascii")
    solid_line = next(line for line in raw.splitlines() if "MANIFOLD_SOLID_BREP(" in line)
    solid_ref = solid_line.split("=", 1)[0]
    ctx_line = next(
        line for line in raw.splitlines() if "GEOMETRIC_REPRESENTATION_CONTEXT(3)" in line
    )
    ctx_ref = ctx_line.split("=", 1)[0]
    injected = (
        f"#9000=( MASS_UNIT() NAMED_UNIT(*) SI_UNIT($,.GRAM.) );\n"
        f"#9001=( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.CENTI.,.METRE.) );\n"
        f"#9002=DERIVED_UNIT_ELEMENT(#9000,1.);\n"
        f"#9003=DERIVED_UNIT_ELEMENT(#9001,-3.);\n"
        f"#9004=DERIVED_UNIT((#9002,#9003));\n"
        f"#9005=PROPERTY_DEFINITION('material property','', {solid_ref});\n"
        f"#9006=MATERIAL_DESIGNATION('Titanium Ti-6Al-4V',(#9005));\n"
        f"#9007=MEASURE_REPRESENTATION_ITEM('mass density',MASS_DENSITY_MEASURE(4.43),#9004);\n"
        f"#9008=REPRESENTATION('material density',(#9007),{ctx_ref});\n"
        f"#9009=PROPERTY_DEFINITION_REPRESENTATION(#9005,#9008);\n"
    )
    cgs_step = raw.replace(
        "ENDSEC;\nEND-ISO-10303-21;", injected + "ENDSEC;\nEND-ISO-10303-21;"
    )
    cgs_imported = decode_step_bytes(cgs_step.encode("ascii"), _CAD_POLICY)
    assert cgs_imported.entity_metadata is not None
    assert len(cgs_imported.entity_metadata.materials) == 1
    assert cgs_imported.entity_metadata.materials[0].material_name == "Titanium Ti-6Al-4V"
    assert cgs_imported.entity_metadata.materials[0].density_si == pytest.approx(4430.0)


def test_step_ap242_tessellated_roundtrip_and_strict_read_step_refusal(
    tmp_path: Path,
) -> None:
    # 1. Closed solid with per-face tags -> TESSELLATED_SOLID + millimeter units + .stpz
    solid = _unit_tet(cell_tags=("bottom", "front", "left", "slant"))
    tess_path = tmp_path / "tet.step"
    exported = write_step_tessellated(tess_path, solid, schema="AP242", unit=MILLIMETER)
    assert exported.report.valid
    assert exported.triangle_count == 4
    assert exported.vertex_count == 4
    assert not exported.compressed
    step_text = tess_path.read_text(encoding="ascii")
    assert "TESSELLATED_SHAPE_REPRESENTATION" in step_text
    assert "TESSELLATED_SOLID" in step_text
    assert "COORDINATES_LIST" in step_text
    assert "TRIANGULATED_FACE" in step_text

    # Strict exact B-Rep reader MUST refuse tessellated-only files!
    with pytest.raises(CadInterchangeError) as refusal:
        read_step(tess_path, _CAD_POLICY, trusted_root=tmp_path)
    assert refusal.value.refusal.reason == "unsupported-entity"

    imported = read_step_tessellated(tess_path, _CAD_POLICY, trusted_root=tmp_path)
    assert imported.report.valid
    assert imported.schema == "AP242"
    assert imported.unit_symbol == "mm"
    assert len(imported.face_groups) == 4
    assert tuple(g.name for g in imported.face_groups) == (
        "bottom",
        "front",
        "left",
        "slant",
    )
    np.testing.assert_allclose(
        np.asarray(imported.surface.mesh.coordinates, dtype=np.float64),
        np.asarray(solid.mesh.coordinates, dtype=np.float64),
        atol=1e-14,
    )
    assert imported.surface.metadata.cell_tags == ("bottom", "front", "left", "slant")

    # Compressed .stpz round-trip for open TESSELLATED_SHELL.
    open_surf = _open_quad_surface()
    stpz_path = tmp_path / "open-quad.stpz"
    exp_open = write_step_tessellated(stpz_path, open_surf)
    assert exp_open.compressed
    assert stpz_path.read_bytes().startswith(b"\x1f\x8b")
    imp_open = read_step_tessellated(stpz_path, _CAD_POLICY, trusted_root=tmp_path)
    assert imp_open.surface.metadata.cell_tags == ("tri_a", "tri_b")
    assert imp_open.surface.mesh.coordinates.shape == (4, 3)

    # 2. Complex triangulated face (triangle strip + fan) + CARTESIAN_POINT_LIST_3D + pnindex + color.
    complex_ap242 = b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('AP242 complex tessellated'),'2;1');
FILE_NAME('complex.step','1970-01-01T00:00:00',(''),(''),'fixture','test','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.));
#2=(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.));
#3=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#4=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1,#2,#3)) REPRESENTATION_CONTEXT('',''));
#5=CARTESIAN_POINT_LIST_3D('pts',((0.,0.,0.),(1.,0.,0.),(1.,1.,0.),(0.,1.,0.),(2.,0.,0.)));
#6=COMPLEX_TRIANGULATED_FACE('strip_face',#5,4,(),$,(1,2,4,3),((1,2,3,4)),());
#7=COLOUR_RGB('red',1.,0.,0.);
#8=FILL_AREA_STYLE_COLOUR('',#7);
#9=FILL_AREA_STYLE('',(#8));
#10=SURFACE_STYLE_FILL_AREA(#9);
#11=SURFACE_SIDE_STYLE('',(#10));
#12=SURFACE_STYLE_USAGE(.BOTH.,#11);
#13=PRESENTATION_STYLE_ASSIGNMENT((#12));
#14=STYLED_ITEM('',(#13),#6);
#15=TESSELLATED_SHELL('shell',(#6),$);
#16=TESSELLATED_SHAPE_REPRESENTATION('tess',(#15),#4);
ENDSEC;
END-ISO-10303-21;
"""
    complex_res = decode_step_tessellated_bytes(complex_ap242, _CAD_POLICY)
    assert len(complex_res.face_groups) == 1
    assert complex_res.face_groups[0].name == "strip_face"
    assert complex_res.face_groups[0].triangle_range == (0, 2)
    assert complex_res.face_groups[0].color_rgb == (1.0, 0.0, 0.0)
    assert int(complex_res.surface.mesh.connectivity.cell_count) == 2


# ---------------------------------------------------------------------------
# 2. 3MF Reader, Single-Object Round-Trip, Multi-Object Assembly & Security
# ---------------------------------------------------------------------------


def test_3mf_single_object_and_multi_object_assembly_roundtrip(tmp_path: Path) -> None:
    # Single-object export -> import round-trip in millimeters.
    tet = _unit_tet(source_id="single-tet")
    single_path = tmp_path / "single.3mf"
    exp = export_surface(single_path, tet, SurfaceExportPolicy(MILLIMETER))
    assert exp.report.file_format is SurfaceFileFormat.THREE_MF
    imp = import_surface(single_path, SurfaceImportPolicy(MILLIMETER))
    assert not imp.report.lossy
    assert imp.report.source_length_unit == MILLIMETER
    assert imp.report.target_length_unit == METER
    assert imp.model.metadata.source_id == "single-tet"
    np.testing.assert_allclose(
        np.asarray(imp.model.mesh.coordinates, dtype=np.float64),
        np.asarray(tet.mesh.coordinates, dtype=np.float64),
        atol=1e-14,
    )

    # Multi-object assembly with transforms & <basematerials>.
    xform_b = np.asarray(
        (
            (0.0, -1.0, 0.0, 2.5),
            (1.0, 0.0, 0.0, -1.25),
            (0.0, 0.0, 1.0, 0.5),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    obj_a = ThreeMfObject(
        name="bracket",
        surface=_unit_tet(source_id="asm-src"),
        material_name="steel",
        color_rgb=(1.0, 0.0, 0.0),
    )
    obj_b = ThreeMfObject(
        name="housing",
        surface=_unit_tet(source_id="asm-src"),
        transform=xform_b,
        material_name="aluminum",
        color_rgb=(0.0, 1.0, 0.0),
    )
    asm_path = tmp_path / "assembly.3mf"
    asm_exp = export_three_mf_assembly(
        asm_path, (obj_a, obj_b), SurfaceExportPolicy(MILLIMETER)
    )
    assert asm_exp.object_count == 2
    assert len(asm_exp.certificates) == 2

    # Per-object assembly import preserves local surfaces, SI transforms, and materials.
    asm_imp = import_three_mf_assembly(asm_path, SurfaceImportPolicy(MILLIMETER))
    assert len(asm_imp.objects) == 2
    ra, rb = asm_imp.objects
    assert ra.name == "bracket"
    assert ra.material_name == "steel"
    assert ra.color_rgb == (1.0, 0.0, 0.0)
    assert ra.transform is None
    assert rb.name == "housing"
    assert rb.material_name == "aluminum"
    assert rb.color_rgb == (0.0, 1.0, 0.0)
    assert rb.transform is not None
    np.testing.assert_allclose(
        np.asarray(rb.transform, dtype=np.float64), xform_b, atol=1e-14
    )

    # Merged import_surface applies transforms and preserves object/material cell_tags.
    merged = import_surface(asm_path, SurfaceImportPolicy(MILLIMETER))
    assert int(merged.model.mesh.connectivity.cell_count) == 8
    tags = merged.model.metadata.cell_tags
    assert any("object_name=bracket" in t and "material_id=steel" in t for t in tags)
    assert any("object_name=housing" in t and "material_id=aluminum" in t for t in tags)
    # Check transformed coordinates of second object are present.
    expected_b_pts = (
        np.asarray(obj_b.surface.mesh.coordinates, dtype=np.float64) @ xform_b[:3, :3].T
        + xform_b[:3, 3]
    )
    np.testing.assert_allclose(
        np.asarray(merged.model.mesh.coordinates, dtype=np.float64)[4:],
        expected_b_pts,
        atol=1e-14,
    )


def test_3mf_components_hierarchy_zip_bomb_and_invalid_unit_refusal(
    tmp_path: Path,
) -> None:
    # Nested <components> with composed transforms (millimeter -> SI meters).
    comp_xml = """<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model" name="leaf_tet">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0"/>
          <vertex x="1000" y="0" z="0"/>
          <vertex x="0" y="1000" z="0"/>
          <vertex x="0" y="0" z="1000"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1"/>
          <triangle v1="0" v2="1" v3="3"/>
          <triangle v1="0" v2="3" v3="2"/>
          <triangle v1="1" v2="2" v3="3"/>
        </triangles>
      </mesh>
    </object>
    <object id="2" type="model" name="subassembly">
      <components>
        <component objectid="1" transform="1 0 0 0 1 0 0 0 1 500 0 0"/>
      </components>
    </object>
  </resources>
  <build>
    <item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 250 0"/>
  </build>
</model>
"""
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    comp_path = tmp_path / "components.3mf"
    with zipfile.ZipFile(comp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", comp_xml)
    imported = import_surface(comp_path, SurfaceImportPolicy(METER, allow_lossy=True))
    pts = np.asarray(imported.model.mesh.coordinates, dtype=np.float64)
    np.testing.assert_allclose(pts[0], (0.5, 0.25, 0.0), atol=1e-14)

    # Invalid unit refusal.
    bad_unit_path = tmp_path / "bad-unit.3mf"
    with zipfile.ZipFile(bad_unit_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr(
            "3D/3dmodel.model", comp_xml.replace('unit="millimeter"', 'unit="furlong"')
        )
    with pytest.raises(SurfaceDataCorruptionError, match="Unsupported 3MF model unit"):
        import_surface(bad_unit_path, SurfaceImportPolicy(METER, allow_lossy=True))

    # Zip-bomb refusal via bounded streaming decompression.
    bomb_path = tmp_path / "bomb.3mf"
    huge_xml = comp_xml + ("<!--" + ("X" * 200_000) + "-->")
    with zipfile.ZipFile(
        bomb_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", huge_xml)
    assert bomb_path.stat().st_size < 4096
    with pytest.raises(SurfaceResourceLimitError):
        import_surface(
            bomb_path,
            SurfaceImportPolicy(
                METER, allow_lossy=True, maximum_file_bytes=65536, maximum_data_bytes=8192
            ),
        )


# ---------------------------------------------------------------------------
# 3. Native glTF 2.0 (.gltf) & Binary GLB (.glb)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("suffix", "fmt"),
    ((".gltf", SurfaceFileFormat.GLTF), (".glb", SurfaceFileFormat.GLB)),
    ids=("gltf", "glb"),
)
def test_gltf_and_glb_roundtrip_normals_bounds_tags_and_fields(
    tmp_path: Path, suffix: str, fmt: SurfaceFileFormat
) -> None:
    model = _unit_tet(
        source_id="tet-gltf",
        cell_tags=("bottom", "front", "left", "slant"),
    )
    temp_field = PortableSurfaceField(
        "temperature",
        SurfaceFieldAssociation.POINT,
        np.asarray((300.0, 310.5, 320.25, 330.0), dtype=np.float32),
    )
    out_path = tmp_path / f"mesh{suffix}"
    # Dyadic coordinates + float32 field are exact in binary32 -> allow_lossy=False passes!
    exported = export_surface(
        out_path,
        model,
        SurfaceExportPolicy(METER, allow_lossy=False),
        fields=(temp_field,),
    )
    assert exported.report.file_format is fmt
    assert not exported.report.lossy
    assert exported.report.vertex_count == 4
    assert exported.report.cell_count == 4

    raw = out_path.read_bytes()
    if fmt is SurfaceFileFormat.GLB:
        magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
        assert magic == b"glTF"
        assert version == 2
        assert total_len == len(raw)
        json_len, json_type = struct.unpack_from("<II", raw, 12)
        assert json_type == 0x4E4F534A
        assert json_len % 4 == 0
        doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
        bin_len, bin_type = struct.unpack_from("<II", raw, 20 + json_len)
        assert bin_type == 0x004E4942
        assert bin_len % 4 == 0
    else:
        doc = json.loads(raw.decode("utf-8"))
        assert doc["buffers"][0]["uri"].startswith(
            "data:application/octet-stream;base64,"
        )

    # Verify accessor POSITION min/max and unit-length NORMALs.
    pos_acc = doc["accessors"][
        doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    ]
    assert pos_acc["min"] == [0.0, 0.0, 0.0]
    assert pos_acc["max"] == [1.0, 1.0, 1.0]
    assert "NORMAL" in doc["meshes"][0]["primitives"][0]["attributes"]
    assert "_PHYDRAX_TEMPERATURE" in doc["meshes"][0]["primitives"][0]["attributes"]
    assert len(doc["meshes"][0]["primitives"]) == 4

    # Import back and verify geometry, tags, metadata, and custom vertex field.
    imported = import_surface(out_path, SurfaceImportPolicy(METER, allow_lossy=False))
    assert not imported.report.lossy
    assert imported.model.metadata.source_id == "tet-gltf"
    assert imported.model.metadata.cell_tags == ("bottom", "front", "left", "slant")
    np.testing.assert_array_equal(
        np.asarray(imported.model.mesh.coordinates, dtype=np.float64),
        np.asarray(model.mesh.coordinates, dtype=np.float64),
    )
    assert len(imported.fields) == 1
    assert imported.fields[0].name == "temperature"
    np.testing.assert_array_equal(imported.fields[0].values, temp_field.values)


def test_gltf_truthful_float32_quantization_gating_scene_and_uri_confinement(
    tmp_path: Path,
) -> None:
    # Non-dyadic coordinate (0.1) cannot be represented bit-identically in float32.
    non_exact = _unit_tet(offset=(0.1, 0.0, 0.0), source_id="non-exact")
    glb_path = tmp_path / "non-exact.glb"
    with pytest.raises(
        SurfaceLossyOperationError, match="float64_to_float32_coordinate_quantization"
    ):
        export_surface(glb_path, non_exact, SurfaceExportPolicy(METER, allow_lossy=False))
    assert not glb_path.exists()

    allowed = export_surface(
        glb_path, non_exact, SurfaceExportPolicy(METER, allow_lossy=True)
    )
    assert allowed.report.lossy
    assert "float64_to_float32_coordinate_quantization" in allowed.report.losses

    # Non-meter export policy must fail closed per glTF 2.0 spec.
    with pytest.raises(SurfaceUnsupportedFormatError, match="meters"):
        export_surface(
            tmp_path / "mm.glb",
            non_exact,
            SurfaceExportPolicy(MILLIMETER, allow_lossy=True),
        )

    # Multi-node scene export with PBR materials & transforms + import verification.
    mat_red = GltfMaterial(
        "copper", (0.9, 0.4, 0.2, 1.0), metallic_factor=0.9, roughness_factor=0.2
    )
    mat_blue = GltfMaterial(
        "ceramic", (0.1, 0.3, 0.8, 1.0), metallic_factor=0.0, roughness_factor=0.8
    )
    shift = np.eye(4, dtype=np.float64)
    shift[:3, 3] = (3.0, -2.0, 1.0)
    scene_path = tmp_path / "scene.glb"
    scene_exp = export_gltf_scene(
        scene_path,
        (
            GltfSceneNode("part_a", _unit_tet(source_id="scene"), material=mat_red),
            GltfSceneNode(
                "part_b", _unit_tet(source_id="scene"), transform=shift, material=mat_blue
            ),
        ),
        SurfaceExportPolicy(METER, allow_lossy=False),
    )
    assert scene_exp.report.vertex_count == 8
    assert scene_exp.report.cell_count == 8
    scene_imp = import_surface(scene_path, SurfaceImportPolicy(METER, allow_lossy=False))
    assert scene_imp.model.metadata.cell_tags == ("part_a",) * 4 + ("part_b",) * 4
    np.testing.assert_allclose(
        np.asarray(scene_imp.model.mesh.coordinates, dtype=np.float64)[4:],
        np.asarray(_unit_tet().mesh.coordinates, dtype=np.float64)
        + np.asarray((3.0, -2.0, 1.0)),
        atol=1e-6,
    )

    # External relative URI escape outside trusted root must be rejected.
    escape_gltf = tmp_path / "escape.gltf"
    escape_gltf.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "buffers": [{"byteLength": 4, "uri": "../secret.bin"}],
                "bufferViews": [],
                "accessors": [],
                "meshes": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        SurfaceDataCorruptionError, match="forbidden outside trusted root"
    ):
        import_surface(escape_gltf, SurfaceImportPolicy(METER, allow_lossy=True))

    # TRS (translation + 90 deg Z rotation + scale) node transform on import.
    verts = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype="<f4")
    idx = np.asarray((0, 1, 2), dtype="<u4")
    raw_buf = verts.tobytes() + idx.tobytes()
    s = float(np.sqrt(0.5))
    trs_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {
                "name": "rotated",
                "mesh": 0,
                "translation": [1.0, 2.0, 3.0],
                "rotation": [0.0, 0.0, s, s],
                "scale": [2.0, 2.0, 2.0],
            }
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}
        ],
        "buffers": [
            {
                "byteLength": len(raw_buf),
                "uri": "data:application/octet-stream;base64,"
                + base64.b64encode(raw_buf).decode("ascii"),
            }
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
            {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": idx.nbytes},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [1.0, 1.0, 0.0],
            },
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
    }
    trs_path = tmp_path / "trs.gltf"
    trs_path.write_text(json.dumps(trs_doc), encoding="utf-8")
    trs_imp = import_surface(trs_path, SurfaceImportPolicy(METER, allow_lossy=True))
    expected_trs = np.asarray(((1.0, 2.0, 3.0), (1.0, 4.0, 3.0), (-1.0, 2.0, 3.0)))
    np.testing.assert_allclose(
        np.asarray(trs_imp.model.mesh.coordinates, dtype=np.float64),
        expected_trs,
        atol=1e-6,
    )
