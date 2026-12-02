import gzip
import struct
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import phydrax as phx


def _manifest(
    artifact_name: Any = "synthetic-medical-image",
    *,
    export_permitted: Any = True,
) -> Any:
    return phx.qualification.ReferenceArtifactManifest(
        artifact_name,
        checksum_algorithm="sha256",
        checksum="0" * 64,
        size_bytes=1,
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=export_permitted,
        export_classification="public",
        nondimensionalization={"length": 1.0},
        uncertainty={"value": 0.0},
        lineage_ids=("synthetic",),
    )


def _deid() -> Any:
    return phx.imaging.DeidentificationEvidence(
        "synthetic-deid", "subject-0", "synthetic", True, True, True
    )


def _derivation() -> Any:
    return phx.measurement.DerivationRecord(
        phx.measurement.DataOrigin.SYNTHETIC,
        phx.measurement.DataStage.RECONSTRUCTED,
        transformation_id="synthetic-test-generator",
    )


def _affine(matrix: Any = None) -> Any:
    contract = phx.SpatialCoordinateContract(
        phx.units.MILLIMETER,
        coordinate_system="cartesian-lps",
        reference_frame="synthetic-patient",
    )
    return phx.imaging.ImageIndexAffine(
        np.eye(4) if matrix is None else matrix,
        "voxel-index",
        contract,
        phx.imaging.ImageAxisConvention.LPS,
    )


def _asset(
    values: Any,
    layout: Any,
    *,
    mask: Any = None,
    affine: Any = None,
    asset_id: Any = "image",
    references: Any = None,
    uncertainty: Any = None,
    quality_flags: Any = (),
) -> Any:
    return phx.imaging.MedicalImageAsset(
        asset_id,
        "synthetic-mri",
        np.asarray(values),
        _affine() if affine is None else affine,
        layout,
        _deid(),
        (_manifest(),) if references is None else references,
        _derivation(),
        valid_mask=mask,
        uncertainty=uncertainty,
        quality_flags=quality_flags,
    )


def test_medical_image_asset_preserves_references_uncertainty_and_quality_flags() -> None:
    values = np.arange(8.0).reshape((2, 2, 2))
    layout = phx.imaging.ImageFieldSpec.named(
        "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    references = (_manifest("source-a"), _manifest("source-b"))
    uncertainty = phx.measurement.IndependentStandardUncertainty(
        np.full(values.shape, 0.25), phx.units.ONE
    )
    flag = phx.measurement.QualityFlag(
        "motion",
        np.broadcast_to(np.eye(2, dtype="bool")[:, :, None], values.shape),
        "Potential motion artifact",
    )
    asset = _asset(
        values,
        layout,
        references=references,
        uncertainty=uncertainty,
        quality_flags=(flag,),
    )

    assert asset.references == references
    assert asset.measurement.references == references
    assert asset.uncertainty is uncertainty
    assert asset.measurement.field.uncertainty is uncertainty
    assert asset.quality_flags[0] is flag
    assert asset.measurement.field.quality_flags[0] is flag

    with pytest.raises(TypeError, match="at least one"):
        _asset(values, layout, references=())
    with pytest.raises(ValueError, match="references must be unique"):
        _asset(values, layout, references=(references[0], references[0]))


def test_image_affine_units_frames_and_qform_conflict() -> None:
    matrix = np.asarray(
        (
            (0.0, -2.0, 0.0, 10.0),
            (1.5, 0.0, 0.0, -4.0),
            (0.0, 0.0, 3.0, 7.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    affine = _affine(matrix)
    index = np.asarray(((0.25, 1.5, 0.75),))
    world = affine.index_to_world(index)
    np.testing.assert_allclose(affine.world_to_index(world), index)
    ras = affine.to_convention(phx.imaging.ImageAxisConvention.RAS)
    np.testing.assert_allclose(ras.index_to_world(index), world * (-1.0, -1.0, 1.0))
    meters = affine.to_unit(phx.units.METER)
    np.testing.assert_allclose(meters.index_to_world(index), world * 1.0e-3)
    with pytest.raises(ValueError, match="qform/sform conflict"):
        phx.imaging.ImageIndexAffine.from_qform_sform(
            qform=np.eye(4),
            sform=np.diag((2.0, 1.0, 1.0, 1.0)),
            source_frame_id="voxel-index",
            coordinate_contract=affine.coordinate_contract,
            axis_convention=phx.imaging.ImageAxisConvention.LPS,
        )


def test_scalar_projection_and_voxel_sampling_reproduce_affine_field() -> None:
    with pytest.raises(ValueError, match="coordinate system disagree"):
        phx.imaging.ImageIndexAffine(
            np.eye(4),
            "voxel-index",
            _affine().coordinate_contract,
            phx.imaging.ImageAxisConvention.RAS,
        )
    values = np.fromfunction(lambda i, j, k: i + 2.0 * j + 3.0 * k, (2, 2, 2))
    layout = phx.imaging.ImageFieldSpec.named(
        "tracer", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    asset = _asset(values, layout)
    query = np.asarray(((0.25, 0.5, 0.75),))
    sampled = (
        phx.spatial_sampling.VoxelObservationPlan(
            values.shape, asset.spatial_affine, query, require_complete_coverage=True
        )
        .prepare()
        .apply(values)
    )
    np.testing.assert_allclose(sampled.values, (3.5,))
    mesh = phx.discretization.CellMesh.from_tetrahedra(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
        np.asarray(((0, 1, 2, 3),)),
    )
    prepared = phx.imaging.ImageToP1ProjectionPlan(
        asset, mesh, asset.spatial_affine.coordinate_contract
    ).prepare()
    projected = prepared.apply(values)
    np.testing.assert_allclose(projected.values, (0.0, 1.0, 2.0, 3.0), atol=1e-12)
    assert bool(projected.evidence.successful)


def test_nifti_export_requires_rights_from_every_reference(tmp_path: Any) -> None:
    values = np.zeros((2, 2, 2), dtype="float64")
    layout = phx.imaging.ImageFieldSpec.named(
        "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    asset = _asset(
        values,
        layout,
        references=(
            _manifest("exportable"),
            _manifest("controlled", export_permitted=False),
        ),
    )

    with pytest.raises(PermissionError, match="export-not-permitted"):
        phx.imaging.NiftiImageProvider().write(asset, tmp_path / "blocked.nii")


def test_nifti_export_requires_explicit_semantic_loss_admission(tmp_path: Any) -> None:
    asset = _asset(
        np.zeros((2, 2, 2), dtype=np.float64),
        phx.imaging.ImageFieldSpec.named(
            "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
        ),
    )
    with pytest.raises(ValueError, match="governed image semantics"):
        phx.imaging.NiftiImageProvider().write(asset, tmp_path / "lossy.nii")


def test_tensor_transfer_reorients_spd_field() -> None:
    tensor = np.broadcast_to(np.diag((3.0, 2.0, 1.0)), (2, 2, 2, 3, 3)).copy()
    layout = phx.imaging.ImageFieldSpec.named(
        "diffusion",
        phx.units.ONE,
        phx.measurement.ValueKind.SYMMETRIC_TENSOR,
        (3, 3),
        "scanner-basis",
    )
    image = phx.imaging.DiffusionTensorImage(_asset(tensor, layout), 0.1)
    rotation = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    result = phx.imaging.TensorImageTransferPlan(
        image, np.asarray(((0.4, 0.4, 0.4),)), "mesh-basis", rotation
    ).execute()
    np.testing.assert_allclose(result.values[0], np.diag((2.0, 3.0, 1.0)), atol=1e-12)
    assert bool(result.evidence.successful)
    with pytest.raises(ValueError, match="orthogonal"):
        phx.imaging.TensorImageTransferPlan(
            image,
            np.asarray(((0.4, 0.4, 0.4),)),
            "mesh-basis",
            2.0 * np.eye(3),
        )


def test_registration_refuses_empty_support_and_non_millimeter_policy() -> None:
    with pytest.raises(ValueError, match="at least one point"):
        phx.imaging.RegistrationEvaluationPlan(
            np.zeros((0, 3)),
            "reference",
            "target",
        )
    with pytest.raises(ValueError, match="canonical millimeter"):
        phx.imaging.RegistrationEvaluationPlan(
            np.zeros((1, 3)),
            "reference",
            "target",
            length_unit=phx.units.METER,
        )


def test_conservative_overlap_has_exact_mass_and_dual_pairing() -> None:
    transfer = phx.imaging.ConservativeVoxelCellTransfer(
        np.asarray((0, 0, 1, 1)),
        np.asarray((0, 1, 0, 1)),
        np.asarray((0.25, 0.75, 0.75, 0.25)),
        np.asarray((1.0, 1.0)),
        np.asarray((1.0, 1.0)),
        source_id="voxels",
        target_id="cells",
    )
    result = transfer.apply(np.asarray((2.0, 4.0)))
    np.testing.assert_allclose(result.values, (3.5, 2.5))
    assert bool(result.evidence.successful)


def test_label_compartments_and_single_oriented_interface() -> None:
    values = np.ones((2, 2, 2), dtype=np.int16)
    values[1] = 2
    layout = phx.imaging.ImageFieldSpec.named(
        "segmentation", phx.units.ONE, phx.measurement.ValueKind.CATEGORICAL
    )
    ontology = phx.imaging.LabelOntology(
        "synthetic-labels",
        "synthetic",
        "1",
        (
            phx.imaging.LabelDefinition(1, "left-label", "Left"),
            phx.imaging.LabelDefinition(2, "right-label", "Right"),
        ),
    )
    labels = phx.imaging.LabelVolume(_asset(values, layout, asset_id="labels"), ontology)
    compartments = (
        phx.geometry.CompartmentDefinition(
            "left", ("left-label",), "material", allowed_neighbor_ids=("right",)
        ),
        phx.geometry.CompartmentDefinition(
            "right", ("right-label",), "material", allowed_neighbor_ids=("left",)
        ),
    )
    interface = phx.geometry.CompartmentInterfaceDefinition(
        "left-right", "left", "right", "exchange"
    )
    complex_ = phx.imaging.build_compartment_complex(labels, compartments, (interface,))
    surfaces = phx.imaging.extract_compartment_surfaces(labels, complex_)
    assert complex_.adjacency.successful
    assert len(surfaces.surfaces) == 1
    assert surfaces.surfaces[0].surface.mesh.entity_set(2).count == 8
    mesh = surfaces.surfaces[0].surface.mesh
    triangles = np.asarray(mesh.blocks[0].vertices)
    points = np.asarray(mesh.coordinates)[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    assert np.all(normals[:, 0] > 0.0)

    reflected_matrix = np.diag((-1.0, 1.0, 1.0, 1.0))
    reflected_labels = phx.imaging.LabelVolume(
        _asset(
            values,
            layout,
            asset_id="reflected-labels",
            affine=_affine(reflected_matrix),
        ),
        ontology,
    )
    reflected_complex = phx.imaging.build_compartment_complex(
        reflected_labels, compartments, (interface,)
    )
    reflected = (
        phx.imaging.extract_compartment_surfaces(reflected_labels, reflected_complex)
        .surfaces[0]
        .surface.mesh
    )
    reflected_triangles = np.asarray(reflected.blocks[0].vertices)
    reflected_points = np.asarray(reflected.coordinates)[reflected_triangles]
    reflected_normals = np.cross(
        reflected_points[:, 1] - reflected_points[:, 0],
        reflected_points[:, 2] - reflected_points[:, 0],
    )
    assert np.all(reflected_normals[:, 0] < 0.0)


def test_probability_transfer_preserves_simplex_and_segmentation_transition() -> None:
    probabilities = np.zeros((2, 2, 2, 2), dtype="float64")
    probabilities[..., 0] = np.fromfunction(lambda i, j, k: (i + j + k) / 3.0, (2, 2, 2))
    probabilities[..., 1] = 1.0 - probabilities[..., 0]
    probability_layout = phx.imaging.ImageFieldSpec.named(
        "tissue-probability",
        phx.units.ONE,
        phx.measurement.ValueKind.PROBABILITY,
        (2,),
    )
    probability_asset = _asset(probabilities, probability_layout)
    transferred = phx.imaging.ProbabilityImageTransferPlan(
        probability_asset, np.asarray(((0.25, 0.5, 0.75),))
    ).execute()
    np.testing.assert_allclose(np.sum(transferred.values, axis=-1), 1.0)
    assert bool(transferred.evidence.successful)

    labels_array = np.zeros((4, 4, 4), dtype=np.int16)
    labels_array[0, 0, 0] = 1
    labels_array[2:, 2:, 2:] = 1
    label_layout = phx.imaging.ImageFieldSpec.named(
        "segmentation", phx.units.ONE, phx.measurement.ValueKind.CATEGORICAL
    )
    ontology = phx.imaging.LabelOntology(
        "binary",
        "synthetic",
        "1",
        (
            phx.imaging.LabelDefinition(0, "background", "Background"),
            phx.imaging.LabelDefinition(1, "tissue", "Tissue"),
        ),
    )
    source_uncertainty = phx.measurement.IndependentStandardUncertainty(
        np.full(labels_array.shape, 0.5), phx.units.ONE
    )
    source_flag = phx.measurement.QualityFlag(
        "reviewed", np.ones(labels_array.shape, dtype="bool"), "Reviewed source voxel"
    )
    labels = phx.imaging.LabelVolume(
        _asset(
            labels_array,
            label_layout,
            asset_id="binary-labels",
            uncertainty=source_uncertainty,
            quality_flags=(source_flag,),
        ),
        ontology,
    )
    uncovered = phx.imaging.LabelImageTransferPlan(
        labels, np.asarray(((10.0, 10.0, 10.0),))
    ).execute()
    assert not bool(uncovered.valid[0])
    assert uncovered.values[0] == 0
    transition = phx.imaging.SegmentationProcessingPlan(
        labels,
        (
            phx.imaging.SegmentationOperation(
                phx.imaging.SegmentationOperationKind.KEEP_LARGEST_COMPONENT,
                "tissue",
                "background",
            ),
        ),
    ).execute()
    assert transition.target.asset.values[0, 0, 0] == 0
    assert transition.reports[0].changed_voxels == 1
    assert transition.target.asset.references == labels.asset.references
    assert transition.target.asset.uncertainty is None
    assert transition.target.asset.measurement.field.uncertainty is None
    assert transition.target.asset.quality_flags[0] is source_flag


def test_compartment_source_scopes_follow_image_lattice_keys() -> None:
    import json

    from phydrax.geometry._compartments import CompartmentMeshingSource
    from phydrax.geometry._source_identity import source_entity_id

    values = np.ones((2, 2, 2), dtype=np.int16)
    values[1] = 2
    layout = phx.imaging.ImageFieldSpec.named(
        "segmentation", phx.units.ONE, phx.measurement.ValueKind.CATEGORICAL
    )
    ontology = phx.imaging.LabelOntology(
        "scope-labels",
        "synthetic",
        "1",
        (
            phx.imaging.LabelDefinition(1, "left-label", "Left"),
            phx.imaging.LabelDefinition(2, "right-label", "Right"),
        ),
    )
    labels = phx.imaging.LabelVolume(
        _asset(values, layout, asset_id="scope-labels"), ontology
    )
    compartments = (
        phx.geometry.CompartmentDefinition(
            "left", ("left-label",), "material", allowed_neighbor_ids=("right",)
        ),
        phx.geometry.CompartmentDefinition(
            "right", ("right-label",), "material", allowed_neighbor_ids=("left",)
        ),
    )
    interface = phx.geometry.CompartmentInterfaceDefinition(
        "left-right", "left", "right", "exchange"
    )
    complex_ = phx.imaging.build_compartment_complex(labels, compartments, (interface,))
    interfaces = phx.imaging.extract_compartment_surfaces(labels, complex_)
    source = CompartmentMeshingSource(
        labels, complex_, interfaces.surfaces[0].surface, interfaces
    )

    def keys(dimension: int) -> set[tuple[str, tuple[str, ...]]]:
        return {
            source.source_entity_key_for_scope(dimension, int(entity_id))
            for entity_id in source.scope_entity_ids(dimension)
        }

    facet_keys = keys(2)
    expected_interface = source_entity_id(
        source.source_id,
        source.source_revision,
        "compartment-interface-facet",
        "left-right",
    )
    expected_outer = {
        source_entity_id(
            source.source_id,
            source.source_revision,
            "compartment-outer-facet",
            json.dumps((source.outer_surface.model_id, region), separators=(",", ":")),
        )
        for region in ("left", "right")
    }
    assert facet_keys == {
        (expected_interface, ()),
        *((name, ()) for name in expected_outer),
    }

    expected_vertex = source_entity_id(
        source.source_id,
        source.source_revision,
        "lattice-vertex",
        json.dumps((1, -1, -1), separators=(",", ":")),
    )
    assert (expected_vertex, ()) in keys(0)
    assert keys(3) == {("left", ()), ("right", ())}
    assert source.scope_entity_ids(1).size > 0
    assert all(source.scope_entity_set_id(dimension) for dimension in range(4))


def _file_manifest(path: Path, name: str) -> phx.qualification.ReferenceArtifactManifest:
    data = path.read_bytes()
    return phx.qualification.ReferenceArtifactManifest(
        name,
        checksum_algorithm="sha256",
        checksum=sha256(data).hexdigest(),
        size_bytes=len(data),
        license_id="synthetic",
        commercial_use_permitted=True,
        redistribution_permitted=True,
        training_use_permitted=True,
        export_permitted=True,
        export_classification="public",
        nondimensionalization={"length": 1.0},
        uncertainty={"value": 0.0},
        lineage_ids=("synthetic",),
    )


def _build_nifti1_bytes(
    values: np.ndarray,
    *,
    endian: str = "<",
    datatype: int = 64,
    bitpix: int = 64,
    pixdim: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    vox_offset: int = 352,
    scl_slope: float = 1.0,
    scl_inter: float = 0.0,
    xyzt_units: int = 2,
    time_offset: float = 0.0,
    qform_code: int = 0,
    sform_code: int = 1,
    quatern: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ),
    sform: np.ndarray | None = None,
    magic: bytes = b"n+1\x00",
) -> bytes:
    header = bytearray(vox_offset)
    struct.pack_into(endian + "i", header, 0, 348)
    dims = [values.ndim, *values.shape] + [1] * (7 - values.ndim)
    struct.pack_into(endian + "8h", header, 40, *dims)
    struct.pack_into(endian + "2h", header, 70, datatype, bitpix)
    struct.pack_into(endian + "8f", header, 76, *pixdim)
    struct.pack_into(endian + "3f", header, 108, float(vox_offset), scl_slope, scl_inter)
    header[123] = xyzt_units
    struct.pack_into(endian + "f", header, 136, time_offset)
    struct.pack_into(endian + "2h", header, 252, qform_code, sform_code)
    struct.pack_into(endian + "6f", header, 256, *quatern)
    smat = (
        np.eye(4, dtype=np.float64)
        if sform is None
        else np.asarray(sform, dtype=np.float64)
    )
    struct.pack_into(
        endian + "12f",
        header,
        280,
        *(float(v) for v in smat[0]),
        *(float(v) for v in smat[1]),
        *(float(v) for v in smat[2]),
    )
    header[344:348] = magic
    dtype_map = {4: "i2", 16: "f4", 64: "f8"}
    file_dtype = np.dtype(endian + dtype_map[datatype])
    voxels = np.asfortranarray(values).astype(file_dtype, copy=False).tobytes(order="F")
    return bytes(header) + voxels


def _build_nifti2_bytes(
    values: np.ndarray,
    *,
    endian: str = "<",
    sform: np.ndarray,
    xyzt_units: int = 2,
    vox_offset: int = 544,
) -> bytes:
    header = bytearray(vox_offset)
    struct.pack_into(endian + "i", header, 0, 540)
    header[4:12] = b"n+2\x00\r\n\x1a\n"
    struct.pack_into(endian + "2h", header, 12, 64, 64)
    dims = [values.ndim, *values.shape] + [1] * (7 - values.ndim)
    struct.pack_into(endian + "8q", header, 16, *dims)
    struct.pack_into(endian + "8d", header, 104, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into(endian + "q", header, 168, vox_offset)
    struct.pack_into(endian + "2d", header, 176, 1.0, 0.0)
    struct.pack_into(endian + "2i", header, 344, 0, 1)
    struct.pack_into(
        endian + "12d",
        header,
        400,
        *(float(v) for v in sform[0]),
        *(float(v) for v in sform[1]),
        *(float(v) for v in sform[2]),
    )
    struct.pack_into(endian + "i", header, 500, xyzt_units)
    voxels = (
        np.asfortranarray(values)
        .astype(np.dtype(endian + "f8"), copy=False)
        .tobytes(order="F")
    )
    return bytes(header) + voxels


def _build_mgh_bytes(
    values: np.ndarray,
    *,
    mgh_type: int = 3,
    good_ras_flag: int = 1,
    spacing: tuple[float, float, float] = (1.5, 2.0, 2.5),
    mdc: np.ndarray | None = None,
    pxyz_c: tuple[float, float, float] = (10.0, -5.0, 3.0),
    tr_ms: float | None = None,
) -> bytes:
    arr = np.asarray(values)
    w, h, d = arr.shape[:3]
    nframes = 1 if arr.ndim == 3 else arr.shape[3]
    header = bytearray(284)
    struct.pack_into(">7i", header, 0, 1, w, h, d, nframes, mgh_type, 0)
    struct.pack_into(">h", header, 28, good_ras_flag)
    if good_ras_flag != 0:
        mat = (
            np.eye(3, dtype=np.float64)
            if mdc is None
            else np.asarray(mdc, dtype=np.float64)
        )
        struct.pack_into(">3f", header, 30, *spacing)
        struct.pack_into(
            ">9f", header, 42, *(float(v) for v in mat.reshape(9, order="F"))
        )
        struct.pack_into(">3f", header, 78, *pxyz_c)
    dtype_map = {
        0: np.dtype("u1"),
        1: np.dtype(">i4"),
        3: np.dtype(">f4"),
        4: np.dtype(">i2"),
    }
    voxels = (
        np.asfortranarray(arr).astype(dtype_map[mgh_type], copy=False).tobytes(order="F")
    )
    footer = b"" if tr_ms is None else struct.pack(">f", tr_ms)
    return bytes(header) + voxels + footer


def test_real_nifti_roundtrip_preserves_values_affine_and_rights(tmp_path: Path) -> None:
    source = tmp_path / "source.nii.gz"
    values = np.arange(8.0, dtype=np.float64).reshape((2, 2, 2))
    values[0, 0, 0] = np.nan
    mask = np.isfinite(values)
    matrix = np.asarray(
        (
            (2.0, 0.0, 0.0, 10.0),
            (0.0, 3.0, 0.0, -4.0),
            (0.0, 0.0, 5.0, 7.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    raw = _build_nifti1_bytes(
        values,
        pixdim=(1.0, 2.0, 3.0, 5.0, 1.0, 1.0, 1.0, 1.0),
        qform_code=1,
        sform_code=1,
        quatern=(0.0, 0.0, 0.0, 10.0, -4.0, 7.0),
        sform=matrix,
    )
    source.write_bytes(gzip.compress(raw, mtime=0))
    reference = _file_manifest(source, "synthetic-nifti")
    layout = phx.imaging.ImageFieldSpec.named(
        "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    provider = phx.imaging.NiftiImageProvider()
    asset = provider.read(
        source,
        layout,
        _deid(),
        reference,
        _derivation(),
        asset_id="nifti",
        modality="synthetic-mri",
        reference_frame="patient",
        valid_mask=mask,
    )
    assert asset.references == (reference,)
    assert asset.metadata is not None
    assert asset.metadata["provider"] == "native-nifti"
    export = provider.write(asset, tmp_path / "restored.nii.gz", allow_semantic_loss=True)
    assert {"references", "derivation", "deidentification", "valid_mask"} <= set(
        export.lost_semantics
    )
    reloaded = provider.read(
        export.path,
        layout,
        _deid(),
        _file_manifest(export.path, "restored-nifti"),
        _derivation(),
        asset_id="nifti-reloaded",
        modality="synthetic-mri",
        reference_frame="patient",
        valid_mask=mask,
    )
    np.testing.assert_array_equal(reloaded.values, values)
    np.testing.assert_array_equal(reloaded.valid_mask, mask)
    np.testing.assert_allclose(reloaded.spatial_affine.matrix, matrix)


def test_real_timed_nifti_roundtrip_preserves_temporal_axis(tmp_path: Path) -> None:
    source = tmp_path / "timed.nii.gz"
    values = np.arange(24.0, dtype=np.float64).reshape((2, 2, 2, 3))
    raw = _build_nifti1_bytes(
        values,
        pixdim=(1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0, 1.0),
        xyzt_units=2 | 8,
        time_offset=0.25,
        qform_code=1,
        sform_code=1,
        sform=np.eye(4, dtype=np.float64),
    )
    source.write_bytes(gzip.compress(raw, mtime=0))
    reference = _file_manifest(source, "timed-nifti")
    time_axis = phx.measurement.SampleTimeAxis(
        "dynamic-series", np.asarray((0.25, 0.35, 0.45)), phx.units.SECOND
    )
    provider = phx.imaging.NiftiImageProvider()
    spec = phx.imaging.ImageFieldSpec.named(
        "dynamic-signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    asset = provider.read(
        source,
        spec,
        _deid(),
        reference,
        _derivation(),
        asset_id="timed",
        modality="dynamic-mri",
        reference_frame="patient",
        time_axis=time_axis,
    )
    export = provider.write(
        asset, tmp_path / "timed-restored.nii.gz", allow_semantic_loss=True
    )
    reloaded = provider.read(
        export.path,
        spec,
        _deid(),
        _file_manifest(export.path, "timed-reloaded"),
        _derivation(),
        asset_id="timed-reloaded",
        modality="dynamic-mri",
        reference_frame="patient",
        time_axis=time_axis,
    )
    np.testing.assert_array_equal(reloaded.values, values)
    with pytest.raises(ValueError, match="time offset"):
        provider.read(
            export.path,
            spec,
            _deid(),
            _file_manifest(export.path, "timed-reloaded"),
            _derivation(),
            asset_id="wrong-start",
            modality="dynamic-mri",
            reference_frame="patient",
            time_axis=phx.measurement.SampleTimeAxis(
                "wrong-start", np.asarray((0.0, 0.1, 0.2)), phx.units.SECOND
            ),
        )


def test_nifti_big_endian_nifti2_vox_offset_scaling_qfac_and_shear(
    tmp_path: Path,
) -> None:
    provider = phx.imaging.NiftiImageProvider()
    spec = phx.imaging.ImageFieldSpec.named(
        "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )

    # Big-endian NIfTI-1 with vox_offset > 352 and scl_slope / scl_inter scaling.
    raw_i16 = np.arange(8, dtype=np.int16).reshape((2, 2, 2))
    be_path = tmp_path / "big_endian_scaled.nii"
    be_affine = np.diag(np.array([1.5, 2.0, 2.5, 1.0], dtype=np.float64))
    be_path.write_bytes(
        _build_nifti1_bytes(
            raw_i16,
            endian=">",
            datatype=4,
            bitpix=16,
            vox_offset=512,
            scl_slope=0.5,
            scl_inter=-10.0,
            sform=be_affine,
        )
    )
    be_asset = provider.read(
        be_path,
        spec,
        _deid(),
        _file_manifest(be_path, "be-scaled"),
        _derivation(),
        asset_id="be-scaled",
        modality="synthetic-ct",
        reference_frame="patient",
    )
    np.testing.assert_allclose(be_asset.values, raw_i16.astype(np.float64) * 0.5 - 10.0)
    np.testing.assert_allclose(be_asset.spatial_affine.matrix, be_affine)

    # NIfTI-2 (540B header, concatenated gzip members).
    n2_vals = np.arange(8.0, dtype=np.float64).reshape((2, 2, 2)) * 3.0
    n2_affine = np.array(
        [
            [2.0, 0.0, 0.0, 5.0],
            [0.0, 2.0, 0.0, -3.0],
            [0.0, 0.0, 4.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    n2_raw = _build_nifti2_bytes(n2_vals, endian=">", sform=n2_affine)
    n2_path = tmp_path / "volume_v2.nii.gz"
    n2_path.write_bytes(
        gzip.compress(n2_raw[:300], mtime=0) + gzip.compress(n2_raw[300:], mtime=0)
    )
    n2_asset = provider.read(
        n2_path,
        spec,
        _deid(),
        _file_manifest(n2_path, "nifti2-be"),
        _derivation(),
        asset_id="nifti2",
        modality="synthetic-mri",
        reference_frame="patient",
    )
    np.testing.assert_array_equal(n2_asset.values, n2_vals)
    np.testing.assert_allclose(n2_asset.spatial_affine.matrix, n2_affine)

    # qfac = -1 reflection roundtrip.
    reflected = np.array(
        [
            [-2.0, 0.0, 0.0, 4.0],
            [0.0, 3.0, 0.0, 1.0],
            [0.0, 0.0, 5.0, -2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    qfac_asset = _asset(
        n2_vals,
        spec,
        affine=phx.imaging.ImageIndexAffine(
            reflected,
            "voxel-index",
            phx.SpatialCoordinateContract(
                phx.units.MILLIMETER,
                coordinate_system="cartesian-ras",
                reference_frame="patient",
            ),
            phx.imaging.ImageAxisConvention.RAS,
        ),
    )
    qfac_export = provider.write(
        qfac_asset, tmp_path / "reflected.nii", allow_semantic_loss=True
    )
    qfac_header = qfac_export.path.read_bytes()[:348]
    assert struct.unpack_from("<h", qfac_header, 252)[0] == 1
    assert struct.unpack_from("<f", qfac_header, 76)[0] == -1.0
    qfac_reloaded = provider.read(
        qfac_export.path,
        spec,
        _deid(),
        _file_manifest(qfac_export.path, "qfac-reloaded"),
        _derivation(),
        asset_id="qfac-reloaded",
        modality="synthetic-mri",
        reference_frame="patient",
    )
    np.testing.assert_allclose(qfac_reloaded.spatial_affine.matrix, reflected)

    # Sheared affine roundtrip: shear guard sets qform_code=0 so no qform/sform conflict occurs.
    sheared = np.array(
        [
            [2.0, 0.4, 0.0, 1.0],
            [0.0, 2.0, 0.25, -2.0],
            [0.0, 0.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    sheared_asset = _asset(
        n2_vals,
        spec,
        affine=phx.imaging.ImageIndexAffine(
            sheared,
            "voxel-index",
            phx.SpatialCoordinateContract(
                phx.units.MILLIMETER,
                coordinate_system="cartesian-ras",
                reference_frame="patient",
            ),
            phx.imaging.ImageAxisConvention.RAS,
        ),
    )
    shear_export = provider.write(
        sheared_asset, tmp_path / "sheared.nii", allow_semantic_loss=True
    )
    shear_header = shear_export.path.read_bytes()[:348]
    assert struct.unpack_from("<2h", shear_header, 252) == (0, 1)
    shear_reloaded = provider.read(
        shear_export.path,
        spec,
        _deid(),
        _file_manifest(shear_export.path, "shear-reloaded"),
        _derivation(),
        asset_id="shear-reloaded",
        modality="synthetic-mri",
        reference_frame="patient",
    )
    np.testing.assert_allclose(shear_reloaded.spatial_affine.matrix, sheared, atol=1e-6)


@pytest.mark.parametrize("has_qform", (True, False))
def test_nifti_geometry_without_sform(tmp_path: Path, has_qform: bool) -> None:
    values = np.arange(24.0).reshape((2, 3, 4))
    source = tmp_path / "geometry.nii"
    axis_component = 1.0 / np.sqrt(3.0)
    source.write_bytes(
        _build_nifti1_bytes(
            values,
            pixdim=(1.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0),
            qform_code=int(has_qform),
            sform_code=0,
            quatern=(axis_component, axis_component, axis_component, 0.0, 0.0, 0.0),
        )
    )
    asset = phx.imaging.NiftiImageProvider().read(
        source,
        phx.imaging.ImageFieldSpec.named(
            "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
        ),
        _deid(),
        _file_manifest(source, "geometry"),
        _derivation(),
        asset_id="geometry",
        modality="synthetic-mri",
        reference_frame="patient",
    )
    if has_qform:
        spacing = np.diag((2.0, 3.0, 4.0))
        rotation = asset.spatial_affine.matrix[:3, :3] @ np.linalg.inv(spacing)
        np.testing.assert_allclose(rotation, np.full((3, 3), 2.0 / 3.0) - np.eye(3))
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    else:
        np.testing.assert_allclose(
            asset.spatial_affine.matrix,
            (
                (-2.0, 0.0, 0.0, 1.0),
                (0.0, 3.0, 0.0, -3.0),
                (0.0, 0.0, 4.0, -6.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )


@pytest.mark.parametrize("compressed", (False, True))
def test_nifti_decoded_limit_bounds_scaled_values(
    tmp_path: Path, compressed: bool
) -> None:
    values = np.arange(64 * 2 * 2, dtype=np.int16).reshape((64, 2, 2))
    raw = _build_nifti1_bytes(values, datatype=4, bitpix=16, scl_slope=0.5)
    source = tmp_path / ("scale.nii.gz" if compressed else "scale.nii")
    source.write_bytes(gzip.compress(raw, mtime=0) if compressed else raw)
    provider = phx.imaging.NiftiImageProvider()
    spec = phx.imaging.ImageFieldSpec.named(
        "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    reference = _file_manifest(source, "scale")
    with pytest.raises(MemoryError, match="maximum_decoded_bytes"):
        provider.read(
            source,
            spec,
            _deid(),
            reference,
            _derivation(),
            asset_id="scale",
            modality="synthetic-mri",
            reference_frame="patient",
            maximum_decoded_bytes=len(raw),
        )
    asset = provider.read(
        source,
        spec,
        _deid(),
        reference,
        _derivation(),
        asset_id="scale",
        modality="synthetic-mri",
        reference_frame="patient",
        maximum_decoded_bytes=values.size * np.dtype(np.float64).itemsize,
    )
    np.testing.assert_array_equal(asset.values, values * 0.5)


def test_freesurfer_mgh_and_mgz_admission_with_ras_and_tr(tmp_path: Path) -> None:
    provider = phx.imaging.NiftiImageProvider()
    spec = phx.imaging.ImageFieldSpec.named(
        "t1", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    values_3d = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    mdc = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    spacing = (1.5, 2.0, 3.0)
    pxyz_c = (12.0, -6.0, 4.0)
    mgh_path = tmp_path / "brain.mgh"
    mgh_path.write_bytes(
        _build_mgh_bytes(
            values_3d,
            mgh_type=3,
            good_ras_flag=1,
            spacing=spacing,
            mdc=mdc,
            pxyz_c=pxyz_c,
        )
    )
    mgh_asset = provider.read(
        mgh_path,
        spec,
        _deid(),
        _file_manifest(mgh_path, "brain-mgh"),
        _derivation(),
        asset_id="brain-mgh",
        modality="structural-mri",
        reference_frame="freesurfer",
    )
    assert mgh_asset.metadata is not None
    assert mgh_asset.metadata["provider"] == "native-mgz"
    np.testing.assert_array_equal(mgh_asset.values, values_3d)
    expected_affine = np.eye(4, dtype=np.float64)
    expected_affine[:3, :3] = mdc @ np.diag(np.array(spacing, dtype=np.float64))
    expected_affine[:3, 3] = np.array(pxyz_c, dtype=np.float64) - expected_affine[
        :3, :3
    ] @ np.array([1.0, 1.5, 2.0], dtype=np.float64)
    np.testing.assert_allclose(mgh_asset.spatial_affine.matrix, expected_affine)

    # Timed 4D .mgz with trailing TR footer (250 ms) validated against SampleTimeAxis.
    values_4d = np.arange(48, dtype=np.int16).reshape((2, 3, 4, 2))
    mgz_path = tmp_path / "dynamic.mgz"
    mgz_path.write_bytes(
        gzip.compress(
            _build_mgh_bytes(
                values_4d,
                mgh_type=4,
                good_ras_flag=1,
                spacing=(1.0, 1.0, 1.0),
                mdc=np.eye(3, dtype=np.float64),
                pxyz_c=(0.0, 0.0, 0.0),
                tr_ms=250.0,
            ),
            mtime=0,
        )
    )
    time_axis = phx.measurement.SampleTimeAxis(
        "mgz-time", np.asarray((0.0, 0.25)), phx.units.SECOND
    )
    count_spec = phx.imaging.ImageFieldSpec.named(
        "dynamic-counts", phx.units.ONE, phx.measurement.ValueKind.COUNT
    )
    mgz_asset = provider.read(
        mgz_path,
        count_spec,
        _deid(),
        _file_manifest(mgz_path, "dynamic-mgz"),
        _derivation(),
        asset_id="dynamic-mgz",
        modality="functional-mri",
        reference_frame="freesurfer",
        time_axis=time_axis,
    )
    assert mgz_asset.metadata is not None
    assert mgz_asset.metadata["provider"] == "native-mgz"
    np.testing.assert_array_equal(mgz_asset.values, values_4d)

    # Default coronal MGH (goodRASFlag=0).
    coronal_path = tmp_path / "default_coronal.mgh"
    coronal_path.write_bytes(_build_mgh_bytes(values_3d, mgh_type=3, good_ras_flag=0))
    coronal_asset = provider.read(
        coronal_path,
        spec,
        _deid(),
        _file_manifest(coronal_path, "coronal-mgh"),
        _derivation(),
        asset_id="coronal-mgh",
        modality="structural-mri",
        reference_frame="freesurfer",
    )
    expected_coronal_mdc = np.array(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64
    )
    np.testing.assert_allclose(
        coronal_asset.spatial_affine.matrix[:3, :3], expected_coronal_mdc
    )


def test_nifti_refuses_qform_sform_conflict_split_magic_and_gzip_bombs(
    tmp_path: Path,
) -> None:
    provider = phx.imaging.NiftiImageProvider()
    spec = phx.imaging.ImageFieldSpec.named(
        "signal", phx.units.ONE, phx.measurement.ValueKind.REAL_SCALAR
    )
    values = np.zeros((2, 2, 2), dtype=np.float64)

    conflict_path = tmp_path / "conflict.nii"
    conflict_path.write_bytes(
        _build_nifti1_bytes(
            values,
            pixdim=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            qform_code=1,
            sform_code=1,
            quatern=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            sform=np.diag(np.array([2.0, 1.0, 1.0, 1.0], dtype=np.float64)),
        )
    )
    with pytest.raises(ValueError, match="qform/sform conflict"):
        provider.read(
            conflict_path,
            spec,
            _deid(),
            _file_manifest(conflict_path, "conflict"),
            _derivation(),
            asset_id="conflict",
            modality="synthetic-mri",
            reference_frame="patient",
        )

    split_path = tmp_path / "split.nii"
    split_path.write_bytes(_build_nifti1_bytes(values, magic=b"ni1\x00"))
    with pytest.raises(ValueError, match="ni1"):
        provider.read(
            split_path,
            spec,
            _deid(),
            _file_manifest(split_path, "split"),
            _derivation(),
            asset_id="split",
            modality="synthetic-mri",
            reference_frame="patient",
        )

    # Gzip bomb 1: tiny header declaring huge dimensions (caught before Stage 2).
    bomb_header = bytearray(352)
    struct.pack_into("<i", bomb_header, 0, 348)
    struct.pack_into("<8h", bomb_header, 40, 3, 2048, 2048, 2048, 1, 1, 1, 1)
    struct.pack_into("<2h", bomb_header, 70, 64, 64)
    struct.pack_into("<8f", bomb_header, 76, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<3f", bomb_header, 108, 352.0, 1.0, 0.0)
    bomb_header[123] = 2
    struct.pack_into("<2h", bomb_header, 252, 0, 1)
    struct.pack_into(
        "<12f",
        bomb_header,
        280,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    bomb_header[344:348] = b"n+1\x00"
    bomb_path = tmp_path / "bomb_header.nii.gz"
    bomb_path.write_bytes(gzip.compress(bytes(bomb_header), mtime=0))
    with pytest.raises(MemoryError, match="maximum_decoded_bytes"):
        provider.read(
            bomb_path,
            spec,
            _deid(),
            _file_manifest(bomb_path, "bomb-header"),
            _derivation(),
            asset_id="bomb",
            modality="synthetic-mri",
            reference_frame="patient",
            maximum_decoded_bytes=1024 * 1024,
        )

    # Gzip bomb 2: small header with huge trailing compressed zeroes exceeding limit.
    small_with_tail = _build_nifti1_bytes(values) + b"\x00" * (2 * 1024 * 1024)
    bomb_tail_path = tmp_path / "bomb_tail.nii.gz"
    bomb_tail_path.write_bytes(gzip.compress(small_with_tail, mtime=0))
    with pytest.raises(MemoryError, match="maximum_decoded_bytes"):
        provider.read(
            bomb_tail_path,
            spec,
            _deid(),
            _file_manifest(bomb_tail_path, "bomb-tail"),
            _derivation(),
            asset_id="bomb-tail",
            modality="synthetic-mri",
            reference_frame="patient",
            maximum_decoded_bytes=4096,
        )
