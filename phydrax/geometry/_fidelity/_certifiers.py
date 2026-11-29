#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Carrier-specific continuous geometric fidelity certifiers."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from ...discretization._cell_geometry import CellGeometrySpec
from ...discretization._cell_mesh import CellMesh
from ...discretization._exact_algebraic_geometry import coefficient_endpoint
from .._domain_boundary import (
    exact_plane_chart,
    MeshingDomainBoundarySource,
)
from .._embedding_state import MeshCertificateFinding
from .._interval_enclosure import (
    IntervalExtensionError,
)
from .._mesh_certificates import (
    MeshCertificateBinding,
)
from .._meshing_domain import SourcePreparation
from .._rational import (
    fraction_endpoint,
)
from .._source_boundary_records import (
    SourceBoundaryChartCover,
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryQuery,
    SurfaceEnvelopeDistanceWitness,
)
from .._source_fidelity_certificate import (
    SourceFidelityCertificate,
    SourceFidelityWitness,
)


if TYPE_CHECKING:
    from ..reconstruction._boundary import ReconstructedTriangleBoundarySource


from ._chart_extraction import (
    _curve_target_chart_rows,
    _integer_vector,
    _is_scoped_internal_core_source,
    _preparation_for_chart_root,
    _source_point_correspondences,
    _surface_query_root,
    _surface_source_chart_rows,
    _surface_target_chart_rows,
)
from ._deviation_bounds import (
    _DerivativeCache,
    _distance_lower,
    _distance_upper,
    _distance_witness_evidence,
    _normal_deviation_for_cell,
    _plane_axes_normal_deviation,
    _triangle_physical_normal,
)
from ._witness_validation import (
    _validate_source_fidelity_witness,
    _validate_surface_envelope_witness,
    validate_source_fidelity_witness,
    ValidatedSourceFidelityWitness,
)


def _certify_source_point_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryPointWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
) -> SourceFidelityCertificate:
    source_rows, source_points, target_points = _source_point_correspondences(
        mesh, geometry, source, witness
    )
    limit = Fraction.from_float(float(tolerance))
    deviations = np.empty((len(source_rows), 2), dtype=np.float64)
    lower_max = Fraction(0)
    upper_max = Fraction(0)
    findings: list[MeshCertificateFinding] = []
    vertex_ids = _integer_vector(witness.vertex_global_ids)
    for row, (source_point, target_point, _source_row, vertex_id) in enumerate(
        zip(source_points, target_points, source_rows, vertex_ids, strict=True)
    ):
        source_lower, source_upper = source_point
        components: list[tuple[Fraction, Fraction]] = []
        for source_low, source_high, target_coordinate in zip(
            source_lower, source_upper, target_point, strict=True
        ):
            difference_lower = target_coordinate - source_high
            difference_upper = target_coordinate - source_low
            lower_float = coefficient_endpoint(difference_lower, upper=False)
            upper_float = coefficient_endpoint(difference_upper, upper=True)
            if not math.isfinite(lower_float) or not math.isfinite(upper_float):
                raise ValueError(
                    "Source point distance enclosure exceeds finite numeric resolution."
                )
            exact_lower = Fraction.from_float(lower_float)
            exact_upper = Fraction.from_float(upper_float)
            absolute_lower = (
                Fraction(0)
                if exact_lower <= 0 <= exact_upper
                else min(abs(exact_lower), abs(exact_upper))
            )
            absolute_upper = max(abs(exact_lower), abs(exact_upper))
            components.append((absolute_lower, absolute_upper))
        distance_lower = _distance_lower(tuple(value[0] for value in components))
        distance_upper = _distance_upper(tuple(value[1] for value in components))
        lower_max = max(lower_max, distance_lower)
        upper_max = max(upper_max, distance_upper)
        deviations[row] = (
            fraction_endpoint(distance_lower, upper=False, saturate=True),
            fraction_endpoint(distance_upper, upper=True, saturate=True),
        )
        if distance_lower > limit:
            findings.append(
                MeshCertificateFinding(
                    "source_point_distance_limit",
                    "violated",
                    "vertex",
                    (vertex_id,),
                    detail="A certified source-point distance lower bound exceeds the requested tolerance.",
                )
            )
        elif distance_upper > limit:
            findings.append(
                MeshCertificateFinding(
                    "source_point_distance_range",
                    "unresolved",
                    "vertex",
                    (vertex_id,),
                    detail="The source-point distance enclosure does not fit within the requested tolerance.",
                )
            )
    if maximum_normal_deviation is not None:
        findings.append(
            MeshCertificateFinding(
                "source_point_normal",
                "unresolved",
                "source_entity",
                detail="A zero-dimensional source point has no oriented normal for this request.",
            )
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        deviations,
        fraction_endpoint(lower_max, upper=False, saturate=True),
        fraction_endpoint(upper_max, upper=True, saturate=True),
        fraction_endpoint(lower_max, upper=False, saturate=True),
        fraction_endpoint(upper_max, upper=True, saturate=True),
        None,
        None,
        vertex_ids,
        tuple(source_rows),
        witness.occurrence_paths,
        witness,
        None,
        tuple(findings),
    )


def _certify_surface_envelope_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SurfaceEnvelopeDistanceWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None = None,
) -> SourceFidelityCertificate:
    if validated is None or not validated.binds(mesh, geometry, source):
        _validate_surface_envelope_witness(mesh, geometry, source, witness)
    source_to_mesh_upper = Fraction.from_float(float(witness.bounds[0]))
    mesh_to_source_upper = Fraction.from_float(float(witness.bounds[1]))
    mesh_to_source_lower = Fraction.from_float(float(witness.bounds[2]))
    chart_findings: tuple[MeshCertificateFinding, ...] = ()
    if witness.derived_source is not None:
        from .._mapped_reference_interpolation import certify_surface_chart_maps

        derived = witness.derived_source
        chart = witness.derived_witness
        if chart is None:
            raise RuntimeError("Validated derived envelope has no source chart witness.")
        target_rows, _, _ = _surface_target_chart_rows(
            mesh, geometry, None, chart, full_source=True
        )
        evidence = certify_surface_chart_maps(
            mesh,
            geometry,
            derived,
            chart,
            target_rows,
            tolerance=tolerance,
            maximum_normal_deviation=None,
        )
        chart_findings = evidence.findings
        # The chart correspondence covers both complete surfaces. Its supremum
        # bounds their Hausdorff distance, including finite-precision displacement.
        deviation = evidence.mesh_to_source_upper
        if not np.isfinite(deviation):
            deviation_bound = None
        else:
            deviation_bound = Fraction.from_float(float(deviation))
        if deviation_bound is None:
            mesh_to_source_lower = Fraction(0)
            mesh_to_source_upper = math.inf
            source_to_mesh_upper = math.inf
        else:
            mesh_to_source_lower = max(
                Fraction(0), mesh_to_source_lower - deviation_bound
            )
            mesh_to_source_upper += deviation_bound
            source_to_mesh_upper += deviation_bound
    limit = Fraction.from_float(float(tolerance))
    findings: list[MeshCertificateFinding] = []
    if chart_findings:
        findings.append(
            MeshCertificateFinding(
                "source_envelope_chart",
                "unresolved",
                "mesh",
                detail="The derived envelope correspondence has unresolved or violated chart evidence.",
            )
        )
    if mesh_to_source_lower > limit:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "violated",
                "mesh",
                detail="The certified envelope separation lower bound exceeds the requested original-source tolerance.",
            )
        )
    elif mesh_to_source_upper > limit:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "unresolved",
                "mesh",
                detail="The continuous envelope-to-original-source upper bound exceeds the request.",
            )
        )
    if source_to_mesh_upper > limit:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "unresolved",
                "mesh",
                detail="The continuous original-source-to-envelope upper bound exceeds the request.",
            )
        )
    if maximum_normal_deviation is not None:
        findings.append(
            MeshCertificateFinding(
                "source_envelope_normal",
                "unresolved",
                "mesh",
                detail="The unsigned-distance envelope witness does not prove oriented-normal deviation.",
            )
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        np.empty((0, 2), dtype=np.float64),
        fraction_endpoint(mesh_to_source_lower, upper=False, saturate=True),
        fraction_endpoint(mesh_to_source_upper, upper=True, saturate=True)
        if isinstance(mesh_to_source_upper, Fraction)
        else mesh_to_source_upper,
        0.0,
        fraction_endpoint(source_to_mesh_upper, upper=True, saturate=True)
        if isinstance(source_to_mesh_upper, Fraction)
        else source_to_mesh_upper,
        None,
        None,
        (),
        (),
        (),
        witness,
        None,
        tuple(findings),
    )


def _certify_distance_witness_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryDistanceWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
) -> SourceFidelityCertificate:
    mesh_lower, mesh_upper, source_upper = _distance_witness_evidence(
        mesh, geometry, source, witness
    )
    limit = Fraction.from_float(float(tolerance))
    findings: list[MeshCertificateFinding] = []
    if mesh_lower > limit:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "violated",
                "mesh",
                detail="A continuous target-boundary distance lower bound exceeds the requested tolerance.",
            )
        )
    elif mesh_upper > limit:
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "unresolved",
                "mesh",
                detail="The continuous target-to-source distance upper bound exceeds the request.",
            )
        )
    if source_upper > min(limit, Fraction.from_float(witness.reverse_tolerance)):
        findings.append(
            MeshCertificateFinding(
                "source_fidelity_tolerance",
                "unresolved",
                "mesh",
                detail="The continuous source-to-target distance upper bound exceeds the request or the witness's reverse tolerance.",
            )
        )
    if maximum_normal_deviation is not None:
        findings.append(
            MeshCertificateFinding(
                "source_distance_normal",
                "unresolved",
                "mesh",
                detail="A distance-only witness does not prove oriented-normal deviation.",
            )
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        np.empty((0, 2), dtype=np.float64),
        fraction_endpoint(mesh_lower, upper=False, saturate=True),
        fraction_endpoint(mesh_upper, upper=True, saturate=True),
        0.0,
        fraction_endpoint(source_upper, upper=True, saturate=True),
        None,
        None,
        (),
        (),
        (),
        witness,
        None,
        tuple(findings),
    )


def _unresolved_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    witness: SourceFidelityWitness | None,
    coverage: SourceBoundaryChartCover | None,
    findings: tuple[MeshCertificateFinding, ...],
) -> SourceFidelityCertificate:
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        np.empty((0, 2), dtype=np.float64),
        0.0,
        math.inf,
        0.0,
        math.inf,
        None if maximum_normal_deviation is None else np.empty((0,), dtype=np.float64),
        None,
        (),
        (),
        (),
        witness,
        coverage,
        findings,
    )


def _certify_face_image_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryFaceImageWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None,
    preparation: SourcePreparation | None,
) -> SourceFidelityCertificate:
    """Certify exact set distance on independently proved face-image supports."""
    if not isinstance(source, MeshingDomainBoundarySource):
        raise TypeError("Face-image fidelity requires its MeshingDomain boundary source.")
    preparation = SourcePreparation.of(source.domain, preparation)
    if validated is None or not validated.binds(mesh, geometry, source):
        from .._source_face_image import validate_source_face_image

        patches = validate_source_face_image(
            mesh, geometry, source, witness, preparation=preparation
        )
    else:
        patches = tuple(
            source.domain.resolve_entity_id(2, entity, occurrence_path=path)
            for entity, path in zip(
                witness.source_entity_ids, witness.occurrence_paths, strict=True
            )
        )
    coverage = source.boundary_chart_cover(preparation=preparation)
    findings = list(coverage.findings)
    if not coverage.complete or coverage.semantics != "certified" or coverage.findings:
        findings.append(
            MeshCertificateFinding(
                "source_boundary_cover",
                "unresolved",
                "source_facet",
                detail="Independent source boundary chart coverage is not complete and certified.",
            )
        )
    normal_bounds = None
    normal_lower = None
    if maximum_normal_deviation is not None:
        signs = np.asarray(witness.orientations, dtype=np.int8)
        reversed_faces = bool(np.any(signs < 0))
        normal_bounds = np.where(signs > 0, 0.0, math.nextafter(math.pi, math.inf))
        normal_lower = math.pi if reversed_faces else 0.0
        if reversed_faces and normal_lower > maximum_normal_deviation:
            findings.append(
                MeshCertificateFinding(
                    "normal_deviation",
                    "violated",
                    "mesh",
                    detail="An exact target-face normal reverses its oriented source patch.",
                )
            )
        elif reversed_faces:
            findings.append(
                MeshCertificateFinding(
                    "normal_deviation",
                    "unresolved",
                    "mesh",
                    detail="The exact reversed normal lies above the represented angular bound.",
                )
            )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        np.zeros((len(patches), 2), dtype=np.float64),
        0.0,
        0.0,
        0.0,
        0.0,
        normal_bounds,
        normal_lower,
        tuple(int(value) for value in witness.cell_global_ids),
        patches,
        witness.occurrence_paths,
        witness,
        coverage,
        tuple(findings),
    )


def _certify_domain_surface_chart_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    domain_coverage: SourceBoundaryChartCover | None = None,
    validated: ValidatedSourceFidelityWitness | None = None,
    preparation: SourcePreparation | None = None,
) -> SourceFidelityCertificate:
    from .._source_interpolation import certify_domain_surface_charts

    domain_source = _surface_query_root(source)
    preparation = _preparation_for_chart_root(source, domain_source, preparation)

    target_rows: tuple[tuple[int, int], ...] | None = None
    if (
        validated is not None
        and validated.binds(mesh, geometry, source)
        and validated.witness is witness
    ):
        target_rows = validated.target_rows
    else:
        validated_target_rows: list[tuple[tuple[int, int], ...]] = []
        _validate_source_fidelity_witness(
            mesh,
            geometry,
            source,
            witness,
            domain_coverage=domain_coverage,
            preparation=preparation,
            target_rows_out=validated_target_rows,
        )
        if validated_target_rows:
            target_rows = validated_target_rows[0]
    patch_rows, charts, plane_patches = _surface_source_chart_rows(domain_source, witness)
    if target_rows is None:
        target_rows, _, _ = _surface_target_chart_rows(
            mesh, geometry, domain_source, witness
        )
    evidence = certify_domain_surface_charts(
        mesh,
        geometry,
        domain_source,
        witness,
        patch_rows,
        target_rows,
        tolerance=tolerance,
        plane_patches=plane_patches,
        preparation=preparation,
    )
    coverage = (
        domain_source.boundary_chart_cover(preparation=preparation)
        if domain_coverage is None
        else domain_coverage
    )
    findings = [*coverage.findings, *evidence.findings]
    if not coverage.complete or coverage.semantics != "certified" or coverage.findings:
        findings.append(
            MeshCertificateFinding(
                "source_boundary_cover",
                "unresolved",
                "source_facet",
                detail="Independent source boundary chart coverage is not complete and certified.",
            )
        )
    normal_bounds = None
    normal_lower_max = Fraction(0)
    if maximum_normal_deviation is not None:
        normal_bounds = np.full(
            (len(evidence.cell_global_ids),), np.inf, dtype=np.float64
        )
        normal_limit = Fraction.from_float(float(maximum_normal_deviation))
        derivatives = _DerivativeCache(preparation)
        for row, (patch, chart) in enumerate(zip(patch_rows, charts, strict=True)):
            if not evidence.target_affine or not evidence.target_affine[row]:
                findings.append(
                    MeshCertificateFinding(
                        "normal_deviation_range",
                        "unresolved",
                        "cell",
                        (evidence.cell_global_ids[row],),
                        detail="Continuous normal deviation requires an affine target chart map.",
                    )
                )
                continue
            target_cross = _triangle_physical_normal(evidence.target_corners[row])
            try:
                if int(patch) in plane_patches:
                    plane_chart = exact_plane_chart(domain_source.domain, int(patch))
                    if plane_chart is None:
                        raise ValueError("Source patch lost its exact plane chart.")
                    normal_evidence = _plane_axes_normal_deviation(
                        plane_chart.first_axis,
                        plane_chart.second_axis,
                        int(domain_source.domain.patches[int(patch)].orientation),
                        target_cross,
                    )
                else:
                    normal_evidence = _normal_deviation_for_cell(
                        domain_source.domain,
                        int(patch),
                        chart,
                        target_cross,
                        derivatives,
                        normal_limit,
                    )
            except (IntervalExtensionError, TypeError, ValueError, FloatingPointError):
                normal_evidence = None
            if normal_evidence is None:
                findings.append(
                    MeshCertificateFinding(
                        "normal_deviation_range",
                        "unresolved",
                        "cell",
                        (evidence.cell_global_ids[row],),
                        detail="Source or target oriented-normal range is singular or unresolved.",
                    )
                )
                continue
            lower, upper = normal_evidence
            normal_lower_max = max(normal_lower_max, lower)
            normal_bounds[row] = fraction_endpoint(upper, upper=True, saturate=True)
            if lower > normal_limit:
                findings.append(
                    MeshCertificateFinding(
                        "normal_deviation_limit",
                        "violated",
                        "cell",
                        (evidence.cell_global_ids[row],),
                        detail="A certified oriented-normal lower bound exceeds the request.",
                    )
                )
            elif upper > normal_limit:
                findings.append(
                    MeshCertificateFinding(
                        "normal_deviation_limit",
                        "unresolved",
                        "cell",
                        (evidence.cell_global_ids[row],),
                        detail="The continuous oriented-normal upper bound exceeds the request.",
                    )
                )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        evidence.deviation_bounds,
        evidence.mesh_to_source_lower,
        evidence.mesh_to_source_upper,
        evidence.source_to_mesh_lower,
        evidence.source_to_mesh_upper,
        normal_bounds,
        None
        if maximum_normal_deviation is None
        else fraction_endpoint(normal_lower_max, upper=False, saturate=True),
        evidence.cell_global_ids,
        tuple(int(value) for value in patch_rows),
        witness.occurrence_paths,
        witness,
        coverage,
        tuple(findings),
    )


def _certify_reconstructed_chart_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: ReconstructedTriangleBoundarySource,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
) -> SourceFidelityCertificate:
    from .. import _source_fidelity as _fidelity_facade

    domain_source = _fidelity_facade._reconstructed_domain_query(source)
    # The query's prepared cover of exactly this domain source.
    domain_certificate = _certify_domain_surface_chart_fidelity(
        mesh,
        geometry,
        domain_source,
        witness,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
        domain_coverage=source.domain_cover,
    )
    coverage = source.boundary_chart_cover()
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        domain_certificate.deviation_bounds,
        domain_certificate.mesh_to_source_lower,
        domain_certificate.mesh_to_source_upper,
        domain_certificate.source_to_mesh_lower,
        domain_certificate.source_to_mesh_upper,
        domain_certificate.normal_deviation_bounds,
        domain_certificate.maximum_normal_deviation_lower,
        domain_certificate.source_cell_global_ids,
        domain_certificate.source_patch_ids,
        domain_certificate.source_occurrence_paths,
        witness,
        coverage,
        domain_certificate.findings,
    )


def _certify_curve_chart_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None = None,
) -> SourceFidelityCertificate:
    from .._curve_boundary import ParametricCurveBoundarySource
    from .._source_interpolation import certify_parametric_curve_chart

    if not isinstance(source, ParametricCurveBoundarySource):
        raise TypeError(
            "A one-dimensional source chart witness requires a parametric curve source."
        )
    validate_source_fidelity_witness(
        mesh, geometry, source, witness if validated is None else validated
    )
    target_rows = _curve_target_chart_rows(mesh, witness)
    evidence = certify_parametric_curve_chart(
        mesh, geometry, source, witness, target_rows, tolerance
    )
    findings = list(evidence.findings)
    normal_bounds = None
    if maximum_normal_deviation is not None:
        normal_bounds = np.full(
            (len(evidence.cell_global_ids),), np.inf, dtype=np.float64
        )
        findings.append(
            MeshCertificateFinding(
                "normal_deviation_range",
                "unresolved",
                "mesh",
                detail="A one-dimensional curve chart does not define an oriented surface normal.",
            )
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        evidence.deviation_bounds,
        evidence.mesh_to_source_lower,
        evidence.mesh_to_source_upper,
        evidence.source_to_mesh_lower,
        evidence.source_to_mesh_upper,
        normal_bounds,
        None,
        evidence.cell_global_ids,
        evidence.chart_rows,
        evidence.occurrence_paths,
        witness,
        None,
        tuple(findings),
    )


def _certify_piecewise_linear_curve_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None = None,
) -> SourceFidelityCertificate:
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource
    from .._source_interpolation import certify_piecewise_linear_curve_charts

    if (
        not isinstance(source, PiecewiseLinearBoundarySource)
        or source.entity_dimension != 1
    ):
        raise TypeError("PWL edge fidelity requires a one-dimensional boundary query.")
    validate_source_fidelity_witness(
        mesh, geometry, source, witness if validated is None else validated
    )
    target_rows = _curve_target_chart_rows(mesh, witness)
    evidence = certify_piecewise_linear_curve_charts(
        mesh, geometry, source, witness, target_rows, tolerance
    )
    findings = list(evidence.findings)
    normal_bounds = None
    if maximum_normal_deviation is not None:
        normal_bounds = np.full(
            (len(evidence.cell_global_ids),), math.inf, dtype=np.float64
        )
        findings.append(
            MeshCertificateFinding(
                "normal_deviation_range",
                "unresolved",
                "mesh",
                detail="A one-dimensional PWL curve does not define an oriented surface normal.",
            )
        )
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        evidence.deviation_bounds,
        evidence.mesh_to_source_lower,
        evidence.mesh_to_source_upper,
        evidence.source_to_mesh_lower,
        evidence.source_to_mesh_upper,
        normal_bounds,
        None,
        evidence.cell_global_ids,
        evidence.chart_rows,
        evidence.occurrence_paths,
        witness,
        None,
        tuple(findings),
    )


def _certify_piecewise_linear_surface_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None = None,
) -> SourceFidelityCertificate:
    from .._affine_plc_boundary import AffinePlcBoundarySource
    from .._mapped_reference_interpolation import certify_surface_chart_maps
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

    if not isinstance(source, (PiecewiseLinearBoundarySource, AffinePlcBoundarySource)):
        raise TypeError("PWL source fidelity requires PiecewiseLinearBoundarySource.")
    validate_source_fidelity_witness(
        mesh, geometry, source, witness if validated is None else validated
    )
    target_rows, _, _ = _surface_target_chart_rows(
        mesh,
        geometry,
        None,
        witness,
        full_source=source.is_full_scope,
    )
    coverage = source.boundary_chart_cover()
    findings: list[MeshCertificateFinding] = list(coverage.findings)
    if not coverage.complete or coverage.semantics != "certified" or coverage.findings:
        findings.append(
            MeshCertificateFinding(
                "source_boundary_cover",
                "unresolved",
                "source_facet",
                detail="Derived PWL boundary charts do not reproduce a complete certified source cover.",
            )
        )
    evidence = certify_surface_chart_maps(
        mesh,
        geometry,
        source,
        witness,
        target_rows,
        tolerance=tolerance,
        maximum_normal_deviation=maximum_normal_deviation,
    )
    findings.extend(evidence.findings)
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        evidence.deviation_bounds,
        evidence.mesh_to_source_lower,
        evidence.mesh_to_source_upper,
        evidence.source_to_mesh_lower,
        evidence.source_to_mesh_upper,
        evidence.normal_deviation_bounds,
        evidence.maximum_normal_deviation_lower,
        evidence.cell_global_ids,
        evidence.chart_rows,
        evidence.occurrence_paths,
        witness,
        coverage,
        tuple(findings),
    )


def _certify_mapped_root_chart_fidelity(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
    *,
    tolerance: float,
    maximum_normal_deviation: float | None,
    validated: ValidatedSourceFidelityWitness | None = None,
) -> SourceFidelityCertificate:
    from .._mapped_reference_boundary import MappedReferenceBoundarySource
    from .._mapped_reference_interpolation import (
        certify_mapped_reference_curve_charts,
        certify_surface_chart_maps,
    )

    if not isinstance(source, MappedReferenceBoundarySource):
        raise TypeError("Mapped-root fidelity requires MappedReferenceBoundarySource.")
    validate_source_fidelity_witness(
        mesh, geometry, source, witness if validated is None else validated
    )
    coverage = None
    if witness.chart_dimension == 2:
        target_rows, _, _ = _surface_target_chart_rows(
            mesh,
            geometry,
            None,
            witness,
            full_source=False,
            partial_target=_is_scoped_internal_core_source(source),
        )
        try:
            coverage = source.boundary_chart_cover()
        except (ArithmeticError, FloatingPointError, TypeError, ValueError):
            coverage = None
        if (
            coverage is None
            or not coverage.complete
            or coverage.semantics != "certified"
            or coverage.findings
        ):
            cover_findings = (
                MeshCertificateFinding(
                    "source_boundary_cover",
                    "unresolved",
                    "source_facet",
                    detail="Mapped root source charts lack a complete continuous source cover.",
                ),
            )
        else:
            cover_findings = ()
        evidence = certify_surface_chart_maps(
            mesh,
            geometry,
            source,
            witness,
            target_rows,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    elif witness.chart_dimension == 1:
        target_rows = _curve_target_chart_rows(mesh, witness)
        cover_findings = ()
        evidence = certify_mapped_reference_curve_charts(
            mesh,
            geometry,
            source,
            witness,
            target_rows,
            tolerance=tolerance,
            maximum_normal_deviation=maximum_normal_deviation,
        )
    else:
        raise ValueError(
            "Mapped-root fidelity supports only one- and two-dimensional source charts."
        )
    findings = [*cover_findings, *evidence.findings]
    binding = MeshCertificateBinding(
        mesh,
        geometry,
        "mapped",
        source=source,
        source_id=source.source_id,
        source_revision=source.source_revision,
    )
    return SourceFidelityCertificate._from_computed(
        binding,
        source,
        tolerance,
        maximum_normal_deviation,
        evidence.deviation_bounds,
        evidence.mesh_to_source_lower,
        evidence.mesh_to_source_upper,
        evidence.source_to_mesh_lower,
        evidence.source_to_mesh_upper,
        evidence.normal_deviation_bounds,
        evidence.maximum_normal_deviation_lower,
        evidence.cell_global_ids,
        evidence.chart_rows,
        evidence.occurrence_paths,
        witness,
        coverage,
        tuple(findings),
    )
