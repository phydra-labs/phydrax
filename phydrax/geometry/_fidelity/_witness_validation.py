#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Source fidelity witness and entity-scope validation."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import (
    cast,
    final,
    get_args,
    Protocol,
    runtime_checkable,
    TYPE_CHECKING,
)

import numpy as np
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._live_proofs import live_content_fingerprint, LiveProofLedger
from ...discretization._cell_geometry import CellGeometrySpec
from ...discretization._cell_geometry_validity import cell_geometry_id
from ...discretization._cell_mesh import CellBlock, CellMesh
from ...discretization._reference_cell import reference_cell_topology
from ...discretization._surface_chart_records import (
    _exact_chart_from_tokens,
    SurfaceChartWitness,
)
from .._domain_boundary import (
    MeshingDomainBoundarySource,
)
from .._embedding_state import MeshCertificateFinding
from .._meshing_domain import SourcePreparation
from .._source_boundary_records import (
    _fractions_from_chart_tokens,
    SourceBoundaryChartCover,
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryProjectionQuery,
    SourceBoundaryQuery,
    SurfaceEnvelopeDistanceWitness,
)
from .._source_fidelity_certificate import (
    SourceFidelityWitness,
)
from .._source_identity import source_entity_id


if TYPE_CHECKING:
    from ...meshing._scope import _SourceEntityScopes
    from ..implicit._adaptive_discovery import (
        AdaptiveImplicitBoundarySource,
        AdaptiveImplicitSurface,
    )


from ._chart_extraction import (
    _area2,
    _cell_global_rows,
    _chart_orientation_vector,
    _curve_target_chart_rows,
    _exact_triangle2,
    _ImplicitTriangleKey,
    _integer_vector,
    _is_scoped_internal_core_source,
    _partition_intersection_areas,
    _preparation_for_chart_root,
    _query_source_corner_rows,
    _require_reference_chart_partition,
    _root_edge_key,
    _same_triangle_chain_boundary,
    _screened_intersection_areas,
    _source_point_correspondences,
    _surface_chart_witness_root,
    _surface_query_root,
    _surface_source_chart_rows,
    _surface_target_chart_rows,
    _target_boundary_triangles,
    _target_vertex_exact_coordinates,
    _validate_surface_root_mesh_bindings,
    _volume_boundary_facet_lookup,
    Point2,
    Triangle2,
)
from ._deviation_bounds import _distance_witness_evidence


_IMPLICIT_WITNESS_BLOCK_ROWS = 4096


def _reconstructed_domain_query(
    source: SourceBoundaryQuery, /
) -> MeshingDomainBoundarySource:
    """The query's prepared whole-domain boundary query, checked current.

    The query proved at construction that its source's persistent domain covers
    exactly its physical triangles; that proof holds while the source still
    reproduces the query's triangles and retains a domain of the same content.
    """
    from ..reconstruction._boundary import (
        domain_binds_source,
        reconstructed_triangle_arrays,
        ReconstructedTriangleBoundarySource,
    )
    from ..reconstruction._core import ReconstructedGeometrySource
    from ..reconstruction._sheet import AuthoredTriangleSheet

    if not isinstance(source, ReconstructedTriangleBoundarySource):
        raise TypeError(
            "Reconstructed source fidelity requires ReconstructedTriangleBoundarySource."
        )
    if not isinstance(
        source.source, (ReconstructedGeometrySource, AuthoredTriangleSheet)
    ):
        raise TypeError(
            "Reconstructed boundary source must retain ReconstructedGeometrySource "
            "or AuthoredTriangleSheet."
        )
    vertices, faces = reconstructed_triangle_arrays(source.source)
    if not np.array_equal(source._vertices, vertices) or not np.array_equal(
        source._faces, faces
    ):
        raise ValueError(
            "Reconstructed triangle query no longer reproduces its source mesh."
        )
    domain = source.source.meshing_domain
    if domain is None:
        raise ValueError(
            "Reconstructed source has no authoritative persistent MeshingDomain."
        )
    if not domain_binds_source(domain, source.source, source._vertices):
        raise ValueError(
            "Reconstructed MeshingDomain changes persistent source vertex/facet IDs."
        )
    query = source.domain_query
    if query is None:
        raise ValueError(source.domain_refusal)
    if domain is not query.domain:
        if domain.domain_id != query.domain.domain_id:
            raise ValueError(
                "Reconstructed source no longer retains the MeshingDomain its query "
                "was proven against."
            )
        domain.require_current()
    query.require_current()
    return query


def _partition_findings(
    source: MeshingDomainBoundarySource,
    witness: SurfaceChartWitness | SourceBoundaryChartWitness,
    preparation: SourcePreparation,
    /,
    *,
    checked_current: bool = False,
    exact_target_charts: tuple[tuple[Point2, ...], ...] | None = None,
    source_chart_rows: tuple[np.ndarray, tuple[Triangle2, ...], frozenset[int]]
    | None = None,
) -> tuple[MeshCertificateFinding, ...]:
    # Currentness fingerprints the whole domain: check once, not per patch, and
    # not again when the caller has just checked this source current.
    if not checked_current:
        source.require_current()
    domain = source.domain
    if isinstance(witness, SurfaceChartWitness):
        patches = np.asarray(witness.patches, dtype=np.int64)
        charts = (
            tuple(
                _exact_chart_from_tokens(witness.chart_rational_tokens, row)
                for row in range(len(patches))
            )
            if exact_target_charts is None
            else exact_target_charts
        )
        if len(charts) != len(patches):
            raise ValueError("Exact target charts must cover the witness rows.")
        plane_patches: frozenset[int] = frozenset()
    else:
        patches, charts, plane_patches = (
            _surface_source_chart_rows(source, witness)
            if source_chart_rows is None
            else source_chart_rows
        )
    target_triangles: dict[int, list[Triangle2]] = {}
    for patch, chart in zip(patches, charts, strict=True):
        if (
            isinstance(witness, SurfaceChartWitness)
            and witness.cell_kind == "quadrilateral"
        ):
            # Partition the exact parameter polygon for the existing triangle
            # intersection proof; the physical target remains a quadrilateral.
            if len(chart) != 4:
                raise ValueError("Quadrilateral source chart must contain four points.")
            triangles = ((chart[0], chart[1], chart[2]), (chart[0], chart[2], chart[3]))
        elif isinstance(witness, SurfaceChartWitness):
            triangles = (_exact_triangle2(chart),)
        else:
            triangles = (cast(Triangle2, chart),)
        target_triangles.setdefault(int(patch), []).extend(triangles)
    findings: list[MeshCertificateFinding] = []
    if isinstance(witness, SurfaceChartWitness) and set(target_triangles) <= set(
        range(len(domain.patches))
    ):
        # The witness still binds every target cell. A scoped query certifies
        # only its declared source patches; their complete partitions remain required.
        selected_patches = set(source.patches)
        target_triangles = {
            patch: triangles
            for patch, triangles in target_triangles.items()
            if patch in selected_patches
        }
    if set(target_triangles) != set(source.patches):
        findings.append(
            MeshCertificateFinding(
                "source_chart_patch_coverage",
                "violated",
                "source_facet",
                detail="Surface chart witness omits or adds a declared source patch.",
            )
        )
        return tuple(findings)
    for patch in source.patches:
        target = tuple(target_triangles.get(patch, ()))
        if not target:
            findings.append(
                MeshCertificateFinding(
                    "source_chart_patch_coverage",
                    "violated",
                    "source_facet",
                    (patch,),
                    detail="A source patch has no complete target chart partition.",
                )
            )
            continue
        target_signed_areas = tuple(_area2(triangle) for triangle in target)
        if isinstance(witness, SurfaceChartWitness):
            source_orientation = int(domain.patches[patch].orientation)
            invalid_orientation = any(
                source_orientation * area <= 0 for area in target_signed_areas
            )
        else:
            invalid_orientation = any(area == 0 for area in target_signed_areas)
        if invalid_orientation:
            findings.append(
                MeshCertificateFinding(
                    "source_chart_orientation",
                    "violated",
                    "source_facet",
                    (patch,),
                    detail="Target material charts reverse the authored source-patch orientation.",
                )
            )
            continue
        plane = patch in plane_patches
        if not plane:
            # Collapsed pole slivers are part of their owner cells' chart preimages.
            slivers = tuple(
                sliver for _, sliver in source.collapsed_pole_slivers(patch, target)
            )
            target = (*target, *slivers)
            target_signed_areas += tuple(_area2(triangle) for triangle in slivers)
        declared, _ = source._trim_partition_reference_unchecked(
            patch, target, preparation, plane=plane
        )
        source_signed_areas = tuple(_area2(triangle) for triangle in declared)
        source_areas = tuple(abs(area) for area in source_signed_areas)
        target_areas = tuple(abs(area) for area in target_signed_areas)
        source_area = sum(source_areas, Fraction(0))
        target_area = sum(target_areas, Fraction(0))
        source_overlap = any(
            area > 0
            for _, _, area in _partition_intersection_areas(
                declared, declared, self_pairs=True
            )
        )
        target_overlap = any(
            area > 0
            for _, _, area in _partition_intersection_areas(
                target, target, self_pairs=True
            )
        )
        target_outside = False
        if not source_overlap and not _same_triangle_chain_boundary(
            declared,
            target,
            first_areas=source_signed_areas,
            second_areas=target_signed_areas,
        ):
            target_covered = [Fraction(0) for _ in target]
            for target_row, _, area in _screened_intersection_areas(
                target, declared, self_pairs=False
            ):
                target_covered[target_row] += area
            target_outside = any(
                covered != area
                for covered, area in zip(target_covered, target_areas, strict=True)
            )
        if source_overlap:
            findings.append(
                MeshCertificateFinding(
                    "source_chart_source_partition",
                    "unresolved",
                    "source_facet",
                    (patch,),
                    detail="Independent source chart triangles have positive-measure overlap.",
                )
            )
        if target_overlap or (
            not source_overlap and (target_outside or target_area != source_area)
        ):
            findings.append(
                MeshCertificateFinding(
                    "source_chart_coverage",
                    "violated",
                    "source_facet",
                    (patch,),
                    detail="Exact chart containment, disjointness, or full trim measure fails.",
                )
            )
    return tuple(findings)


def _validate_piecewise_linear_chart_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
) -> None:
    from .._affine_plc_boundary import AffinePlcBoundarySource
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

    if not isinstance(source, (PiecewiseLinearBoundarySource, AffinePlcBoundarySource)):
        raise TypeError("PWL chart validation requires PiecewiseLinearBoundarySource.")
    if (
        source.entity_dimension != witness.chart_dimension
        or witness.chart_dimension not in (1, 2)
    ):
        raise ValueError(
            "PWL chart witness changes the selected source stratum dimension."
        )
    if mesh.ambient_dimension != 3 or mesh.topological_dimension not in (1, 2, 3):
        raise ValueError("PWL boundary fidelity requires a target mesh in three-space.")
    source.validate_chart_witness(witness)
    if witness.chart_dimension == 1:
        if witness.reference_dimension != mesh.topological_dimension:
            raise ValueError(
                "PWL edge witness changes the target parent-cell reference dimension."
            )
        _curve_target_chart_rows(mesh, witness)
        by_chart: dict[str, list[tuple[Fraction, Fraction]]] = {}
        for row, chart_id in enumerate(witness.source_chart_ids):
            parameters = _fractions_from_chart_tokens(
                witness.source_parameter_rational_tokens, row
            )
            first, last = parameters[0][0], parameters[1][0]
            if first == last:
                raise ValueError(
                    "PWL source edge chart pieces must have positive parameter length."
                )
            by_chart.setdefault(chart_id, []).append((min(first, last), max(first, last)))
        if set(by_chart) != set(source.chart_ids):
            raise ValueError("PWL edge witness omits or adds a selected source edge.")
        for intervals in by_chart.values():
            cursor = Fraction(0)
            for lower, upper in sorted(intervals):
                if lower != cursor:
                    raise ValueError(
                        "PWL source edge parameter pieces overlap or leave a gap."
                    )
                cursor = upper
            if cursor != 1:
                raise ValueError("PWL source edge witness omits part of a complete edge.")
        return
    if mesh.topological_dimension not in (2, 3):
        raise ValueError(
            "PWL surface charts require a two- or three-dimensional target mesh."
        )
    expected_reference_dimension = (
        2
        if np.asarray(witness.target_face_vertex_global_ids).size
        or mesh.topological_dimension == 2
        else mesh.topological_dimension
    )
    if witness.reference_dimension != expected_reference_dimension:
        raise ValueError("PWL chart witness changes the target reference dimension.")
    _, _, target_orientations = _surface_target_chart_rows(
        mesh,
        geometry,
        None,
        witness,
        full_source=source.is_full_scope,
    )
    by_chart: dict[str, list[Triangle2]] = {}
    source_orientations: list[int] = []
    standard: Triangle2 = (
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
    )
    for row, chart_id in enumerate(witness.source_chart_ids):
        parameters = _exact_triangle2(
            _fractions_from_chart_tokens(witness.source_parameter_rational_tokens, row)
        )
        by_chart.setdefault(chart_id, []).append(parameters)
        source_orientations.append(1 if _area2(parameters) > 0 else -1)
    if set(by_chart) != set(source.chart_ids):
        raise ValueError("PWL chart witness omits or adds a selected source facet.")
    for pieces in by_chart.values():
        _require_reference_chart_partition(tuple(pieces), (standard,))
    expected_orientations = tuple(
        source_sign * target_sign
        for source_sign, target_sign in zip(
            source_orientations, target_orientations, strict=True
        )
    )
    if expected_orientations != _chart_orientation_vector(witness):
        raise ValueError("PWL chart witness changes source/target orientation ancestry.")


_VALIDATION_TOKEN = object()

# Outcomes hold only immutable findings and target row indices, never operands.
_VALIDATED_WITNESSES: LiveProofLedger[
    tuple[tuple[MeshCertificateFinding, ...] | None, tuple[tuple[int, int], ...] | None]
] = LiveProofLedger()


@final
class ValidatedSourceFidelityWitness(tuple):
    """A source-fidelity witness validated against exact operand objects.

    Only :func:`validate_source_fidelity_witness` creates it. It binds the mesh,
    coordinate map, source query and witness by object identity; all four are
    immutable, so handing it on together with those same objects proves the
    validation without repeating it. Any other operand is validated again.
    """

    __slots__ = ()

    def __new__(
        cls,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: SourceBoundaryQuery,
        witness: SourceFidelityWitness,
        /,
        *,
        partition_findings: tuple[MeshCertificateFinding, ...] | None,
        target_rows: tuple[tuple[int, int], ...] | None,
        token: object,
    ) -> ValidatedSourceFidelityWitness:
        if token is not _VALIDATION_TOKEN:
            raise TypeError(
                "Validated witnesses are created only by validate_source_fidelity_witness."
            )
        return tuple.__new__(
            cls, (mesh, geometry, source, witness, partition_findings, target_rows)
        )

    @property
    def mesh(self) -> CellMesh:
        return self[0]

    @property
    def geometry(self) -> CellGeometrySpec:
        return self[1]

    @property
    def source(self) -> SourceBoundaryQuery:
        return self[2]

    @property
    def witness(self) -> SourceFidelityWitness:
        return self[3]

    @property
    def partition_findings(self) -> tuple[MeshCertificateFinding, ...] | None:
        return self[4]

    @property
    def target_rows(self) -> tuple[tuple[int, int], ...] | None:
        return self[5]

    def binds(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        source: SourceBoundaryQuery,
        /,
    ) -> bool:
        """Whether this validation was made against exactly these operands."""
        return self.mesh is mesh and self.geometry is geometry and self.source is source


def validate_source_fidelity_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceFidelityWitness | ValidatedSourceFidelityWitness,
    /,
) -> ValidatedSourceFidelityWitness:
    """Revalidate witness identity and its actual source/target mathematical premises.

    A :class:`ValidatedSourceFidelityWitness` made for these exact operands is
    returned unchanged; for other operands its witness is validated again. A
    validation this process completed on these same live, unchanged operands
    is not repeated.
    """
    if isinstance(witness, ValidatedSourceFidelityWitness):
        if witness.binds(mesh, geometry, source):
            return witness
        witness = witness.witness
    operands = (mesh, geometry, source, witness)
    validated = _VALIDATED_WITNESSES.find(operands)
    if validated is None:
        fingerprint = live_content_fingerprint(operands)
        validated_target_rows: list[tuple[tuple[int, int], ...]] = []
        partition_findings = _validate_source_fidelity_witness(
            mesh,
            geometry,
            source,
            witness,
            target_rows_out=validated_target_rows,
        )
        target_rows = validated_target_rows[0] if validated_target_rows else None
        _VALIDATED_WITNESSES.record(
            operands, fingerprint, (partition_findings, target_rows)
        )
    else:
        partition_findings, target_rows = validated
    return ValidatedSourceFidelityWitness(
        mesh,
        geometry,
        source,
        witness,
        partition_findings=partition_findings,
        target_rows=target_rows,
        token=_VALIDATION_TOKEN,
    )


def _validate_source_fidelity_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceFidelityWitness,
    /,
    *,
    domain_coverage: SourceBoundaryChartCover | None = None,
    preparation: SourcePreparation | None = None,
    target_rows_out: list[tuple[tuple[int, int], ...]] | None = None,
) -> tuple[MeshCertificateFinding, ...] | None:
    # `domain_coverage`: the domain source's chart cover, already computed by a
    # caller that holds it (a reconstructed query's prepared domain cover).
    # `preparation`: the caller's `SourcePreparation` of the domain source.
    if not isinstance(source, SourceBoundaryQuery):
        raise TypeError("source must implement SourceBoundaryQuery.")
    if not isinstance(witness, get_args(SourceFidelityWitness.__value__)):
        raise TypeError(
            "witness must be a member of the exported SourceFidelityWitness union."
        )
    from .._mapped_reference_boundary import MappedReferenceBoundarySource

    if isinstance(source, MappedReferenceBoundarySource):
        from ..._physical import SpatialCoordinateContract

        contract = source.coordinate_contract
        if not isinstance(contract, SpatialCoordinateContract):
            raise TypeError(
                "Mapped root fidelity requires its domain-owned SpatialCoordinateContract."
            )
        if contract is not source.domain.coordinate_contract or not contract.spatial_id:
            raise ValueError(
                "Mapped root fidelity must use the identity-bound domain coordinate contract."
            )
    from .._surface_source_support import SurfaceNativeRestrictionBoundarySource

    if isinstance(witness, SourceBoundaryFaceImageWitness):
        if not isinstance(source, MeshingDomainBoundarySource):
            raise TypeError(
                "Face-image witness requires its MeshingDomain boundary source."
            )
        from .._source_face_image import validate_source_face_image

        validate_source_face_image(
            mesh, geometry, source, witness, preparation=preparation
        )
        return

    if isinstance(witness, SourceBoundaryDistanceWitness):
        _distance_witness_evidence(mesh, geometry, source, witness)
        return
    if isinstance(witness, SurfaceEnvelopeDistanceWitness):
        _validate_surface_envelope_witness(mesh, geometry, source, witness)
        return
    if isinstance(witness, SourceBoundaryPointWitness):
        _source_point_correspondences(mesh, geometry, source, witness)
        return
    if isinstance(witness, SurfaceChartWitness):
        domain_source = _surface_chart_witness_root(source, mesh, geometry)
        if domain_source is None:
            raise TypeError(
                "Surface fidelity requires a retained MeshingDomain source query."
            )
        _validate_surface_root_mesh_bindings(mesh, geometry, source, witness)
        renewed = SurfaceChartWitness(
            geometry_id=witness.geometry_id,
            topology_id=witness.topology_id,
            domain_id=witness.domain_id,
            cell_kind=witness.cell_kind,
            cell_global_ids=np.asarray(witness.cell_global_ids),
            patches=np.asarray(witness.patches),
            charts=np.asarray(witness.charts),
            chart_rational_tokens=witness.chart_rational_tokens,
            source_root_cell_ids=np.asarray(witness.source_root_cell_ids),
            source_piece_ids=witness.source_piece_ids,
            geometry_entity_ids=witness.geometry_entity_ids,
            occurrence_paths=witness.occurrence_paths,
            root_mesh_cell_bindings=witness.root_mesh_cell_bindings,
        )
        from .._surface_source_support import validate_surface_source_pieces

        exact_charts = tuple(
            _exact_chart_from_tokens(witness.chart_rational_tokens, row)
            for row in range(len(witness.source_piece_ids))
        )

        validate_surface_source_pieces(
            domain_source.domain,
            np.asarray(witness.patches),
            np.asarray(witness.charts),
            np.asarray(witness.source_root_cell_ids),
            witness.source_piece_ids,
            exact_charts=exact_charts,
            cell_kind=witness.cell_kind,
        )
        if renewed.witness_id != witness.witness_id:
            raise ValueError(
                "Surface chart witness identity does not reproduce its current arrays."
            )
        findings = _partition_findings(
            domain_source,
            witness,
            _preparation_for_chart_root(source, domain_source, preparation),
            exact_target_charts=exact_charts,
        )
        if any(finding.status != "certified" for finding in findings):
            raise ValueError(
                "Surface chart witness is not a complete reference partition."
            )
        _chart_point_tables(
            domain_source, witness, mesh, geometry, exact_charts=exact_charts
        )
        return findings
    if (
        witness.mesh_id != mesh.mesh_id
        or witness.geometry_id != cell_geometry_id(geometry)
        or witness.topology_id != mesh.topology_id
        or witness.source_id != source.source_id
        or witness.source_revision != source.source_revision
    ):
        raise ValueError(
            "Source chart witness is bound to different source, mesh, or geometry operands."
        )
    renewed = SourceBoundaryChartWitness(
        mesh_id=witness.mesh_id,
        geometry_id=witness.geometry_id,
        topology_id=witness.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        chart_dimension=witness.chart_dimension,
        reference_dimension=witness.reference_dimension,
        cell_global_ids=np.asarray(witness.cell_global_ids),
        entity_global_ids=np.asarray(witness.entity_global_ids),
        local_entity_indices=np.asarray(witness.local_entity_indices),
        target_reference_vertices=np.asarray(witness.target_reference_vertices),
        target_reference_rational_tokens=witness.target_reference_rational_tokens,
        target_face_vertex_global_ids=np.asarray(witness.target_face_vertex_global_ids),
        source_chart_ids=witness.source_chart_ids,
        source_entity_ids=witness.source_entity_ids,
        occurrence_paths=witness.occurrence_paths,
        source_parameters=np.asarray(witness.source_parameters),
        source_parameter_rational_tokens=witness.source_parameter_rational_tokens,
        orientations=np.asarray(witness.orientations),
        implicit_cell_keys=np.asarray(witness.implicit_cell_keys),
        implicit_root_edge_keys=np.asarray(witness.implicit_root_edge_keys),
        cad_plc=witness.cad_plc,
        cad_curve_association=witness.cad_curve_association,
        cad_root_cell_ids=witness.cad_root_cell_ids,
    )
    if renewed.witness_id != witness.witness_id:
        raise ValueError(
            "Source chart witness identity does not reproduce its current arrays."
        )
    if witness.cad_plc is not None:
        from .._surface_source_support import _same_tree_content

        charts = witness.cad_plc.cad_source_charts
        if (
            not isinstance(source, MeshingDomainBoundarySource)
            or not _same_tree_content(source.domain, charts.domain)
            or not set(source.patches).issubset(charts.boundary_source.patches)
        ):
            raise ValueError(
                "CAD witness source query must retain its PLC domain and scope."
            )
        source.require_current()
        if witness.cad_curve_association is not None:
            witness.cad_curve_association.validate_target(mesh.entity_set(1))

    if isinstance(source, MappedReferenceBoundarySource):
        if witness.source_query_id != source.query_id:
            raise ValueError(
                "Mapped root chart witness changes its source query identity."
            )
        if witness.implicit_cell_keys.shape != (
            0,
            4,
        ) or witness.implicit_root_edge_keys.shape != (0, 3, 2, 3):
            raise ValueError(
                "Mapped root chart witness carries foreign implicit ancestry."
            )
        source.validate_chart_witness(witness)
        if witness.chart_dimension == 1:
            if witness.reference_dimension != mesh.topological_dimension:
                raise ValueError(
                    "Mapped root curve witness changes the target reference dimension."
                )
            _curve_target_chart_rows(mesh, witness)
            return
        if witness.chart_dimension == 2:
            polyhedral = np.asarray(witness.target_face_vertex_global_ids).size != 0
            expected_reference_dimension = (
                2
                if polyhedral or mesh.topological_dimension == 2
                else mesh.topological_dimension
            )
            if witness.reference_dimension != expected_reference_dimension:
                raise ValueError(
                    "Mapped root surface witness changes the target reference dimension."
                )
            _, _, target_orientation = _surface_target_chart_rows(
                mesh,
                geometry,
                None,
                witness,
                full_source=False,
                partial_target=_is_scoped_internal_core_source(source),
            )
            parameters = tuple(
                _exact_triangle2(
                    _fractions_from_chart_tokens(
                        witness.source_parameter_rational_tokens, row
                    )
                )
                for row in range(len(witness.source_chart_ids))
            )
            source_orientation = tuple(
                1 if _area2(triangle) > 0 else -1 for triangle in parameters
            )
            if tuple(
                source_sign * target_sign
                for source_sign, target_sign in zip(
                    source_orientation, target_orientation, strict=True
                )
            ) != _chart_orientation_vector(witness):
                raise ValueError(
                    "Mapped root chart witness changes source/target orientation ancestry."
                )
            return
        raise ValueError(
            "Mapped root fidelity supports only curve and surface chart witnesses."
        )
    from .._affine_plc_boundary import AffinePlcBoundarySource
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

    if isinstance(source, (PiecewiseLinearBoundarySource, AffinePlcBoundarySource)):
        if (
            witness.chart_dimension != source.entity_dimension
            or source.entity_dimension not in (1, 2)
        ):
            raise ValueError(
                "PWL chart witness changes the selected source stratum dimension."
            )
        _validate_piecewise_linear_chart_witness(mesh, geometry, source, witness)
        return

    from .._curve_boundary import ParametricCurveBoundarySource

    if isinstance(source, ParametricCurveBoundarySource) and witness.chart_dimension == 1:
        from .._source_interpolation import _curve_chart_partition

        if (
            witness.source_query_id != source.query_id
            or witness.reference_dimension != mesh.topological_dimension
            or mesh.ambient_dimension != source.ambient_dimension
            or witness.implicit_cell_keys.shape != (0, 4)
            or witness.implicit_root_edge_keys.shape != (0, 3, 2, 3)
        ):
            raise ValueError(
                "Curve chart witness changes its source query or mesh dimension."
            )
        source.require_current()
        _curve_chart_partition(source, witness)
        _curve_target_chart_rows(mesh, witness)
        return
    from ..reconstruction._boundary import ReconstructedTriangleBoundarySource

    if (
        isinstance(source, ReconstructedTriangleBoundarySource)
        and witness.chart_dimension == 2
    ):
        from .. import _source_fidelity as _fidelity_facade

        domain_source = _fidelity_facade._reconstructed_domain_query(source)
        if witness.source_query_id != domain_source.source_scope_id:
            raise ValueError(
                "Reconstructed chart witness changes its persistent source scope."
            )
        source_chart_rows = _surface_source_chart_rows(domain_source, witness)
        _, charts, _ = source_chart_rows
        findings = _partition_findings(
            domain_source,
            witness,
            _preparation_for_chart_root(source, domain_source, preparation),
            checked_current=True,
            source_chart_rows=source_chart_rows,
        )
        if any(finding.status != "certified" for finding in findings):
            raise ValueError(
                "Reconstructed source chart witness is not a complete exact partition."
            )
        _, _, target_orientation = _surface_target_chart_rows(
            mesh, geometry, domain_source, witness
        )
        source_orientation = tuple(1 if _area2(chart) > 0 else -1 for chart in charts)
        if tuple(
            source_sign * target_sign
            for source_sign, target_sign in zip(
                source_orientation, target_orientation, strict=True
            )
        ) != _chart_orientation_vector(witness):
            raise ValueError(
                "Reconstructed source chart witness changes oriented ancestry."
            )
        return
    if witness.chart_dimension == 2:
        try:
            domain_source = _surface_query_root(source)
        except TypeError:
            domain_source = None
        if domain_source is not None:
            polyhedral = np.asarray(witness.target_face_vertex_global_ids).size != 0
            expected_reference_dimension = 2 if polyhedral else mesh.topological_dimension
            if (
                witness.source_query_id != domain_source.source_scope_id
                or witness.reference_dimension != expected_reference_dimension
                or witness.implicit_cell_keys.shape != (0, 4)
                or witness.implicit_root_edge_keys.shape != (0, 3, 2, 3)
            ):
                raise ValueError("Surface chart witness changes its domain source scope.")
            if isinstance(source, SurfaceNativeRestrictionBoundarySource):
                source.require_current()
            else:
                domain_source.require_current()
            source_chart_rows = _surface_source_chart_rows(domain_source, witness)
            _, charts, _ = source_chart_rows
            preparation = _preparation_for_chart_root(source, domain_source, preparation)
            findings = _partition_findings(
                domain_source,
                witness,
                preparation,
                checked_current=not isinstance(
                    source, SurfaceNativeRestrictionBoundarySource
                ),
                source_chart_rows=source_chart_rows,
            )
            if any(finding.status != "certified" for finding in findings):
                raise ValueError(
                    "Surface source chart witness is not a complete exact partition."
                )
            target_rows, _, target_orientation = _surface_target_chart_rows(
                mesh, geometry, domain_source, witness
            )
            source_orientation = tuple(1 if _area2(chart) > 0 else -1 for chart in charts)
            if tuple(
                source_sign * target_sign
                for source_sign, target_sign in zip(
                    source_orientation, target_orientation, strict=True
                )
            ) != _chart_orientation_vector(witness):
                raise ValueError(
                    "Surface source chart witness changes target/source chart orientation."
                )
            coverage = (
                domain_source.boundary_chart_cover(preparation=preparation)
                if domain_coverage is None
                else domain_coverage
            )
            if (
                not coverage.complete
                or coverage.semantics != "certified"
                or coverage.findings
            ):
                raise ValueError(
                    "Surface source query does not reproduce a complete exact chart cover."
                )
            if target_rows_out is not None:
                target_rows_out.append(target_rows)
            return
    from ..implicit._adaptive_discovery import AdaptiveImplicitBoundarySource

    if witness.chart_dimension == 2 and (
        isinstance(source, AdaptiveImplicitBoundarySource)
        or isinstance(source, _AdaptiveImplicitBoundaryCarrier)
    ):
        _validate_implicit_source_witness(mesh, geometry, source, witness)
        return
    raise TypeError("No source fidelity validator supports this witness/source pair.")


def _chart_point_tables(
    source: MeshingDomainBoundarySource,
    witness: SurfaceChartWitness,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    /,
    *,
    exact_charts: tuple[tuple[Point2, ...], ...] | None = None,
) -> tuple[
    dict[int, tuple[int, int, tuple[int, tuple[Point2, ...]]]],
    tuple[int, ...],
    tuple[int, ...],
    tuple[tuple[str, ...], ...],
]:

    domain = source.domain
    witness_ids = _integer_vector(witness.cell_global_ids)
    witness_patches = _integer_vector(witness.patches)
    witness_charts = (
        tuple(
            _exact_chart_from_tokens(witness.chart_rational_tokens, row)
            for row in range(len(witness_ids))
        )
        if exact_charts is None
        else exact_charts
    )
    if (
        witness.domain_id != domain.domain_id
        or witness.geometry_id != cell_geometry_id(geometry)
        or witness.topology_id != mesh.topology_id
    ):
        raise ValueError(
            "Surface chart witness is bound to a different domain, map, or topology."
        )
    mesh_cells: dict[int, tuple[int, int, CellBlock]] = {}
    for block_index, block in enumerate(mesh.blocks):
        if not isinstance(block, CellBlock) or block.cell_kind != witness.cell_kind:
            raise ValueError(
                "Surface chart cell kind must match every target mesh block."
            )
        block_ids = _integer_vector(block.global_ids)
        for row in range(len(block_ids)):
            cell_id = block_ids[row]
            if cell_id in mesh_cells:
                raise ValueError("Target mesh repeats a surface cell identity.")
            mesh_cells[cell_id] = (block_index, row, block)
    if tuple(sorted(mesh_cells)) != witness_ids:
        raise ValueError(
            "Surface chart witness must bind every target cell global ID exactly once."
        )
    if len(witness_patches) != len(witness_ids):
        raise ValueError(
            "Surface chart patch rows must align with target cell identities."
        )
    patch_ids = np.empty((len(witness_ids),), dtype=np.int64)
    occurrence_by_id: dict[int, tuple[str, ...]] = {}
    for witness_row, (cell_id, patch) in enumerate(
        zip(witness_ids, witness_patches, strict=True)
    ):
        if patch < 0 or patch >= len(domain.patches):
            raise ValueError("Surface chart witness names an absent source patch.")
        expected_entity = domain.entity_id(2, patch)
        if witness.geometry_entity_ids[witness_row] != expected_entity:
            raise ValueError(
                "Surface chart witness changes the authored source-face identity."
            )
        expected_path = domain.source_occurrences[2][patch]
        if witness.occurrence_paths[witness_row] != expected_path:
            raise ValueError(
                "Surface chart witness changes the source-face occurrence path."
            )
        patch_ids[witness_row] = patch
        occurrence_by_id[cell_id] = expected_path
    by_id: dict[int, tuple[int, tuple[Point2, ...]]] = {
        cell_id: (witness_patches[row], witness_charts[row])
        for row, cell_id in enumerate(witness_ids)
    }
    selected_patches = set(source.patches)
    rows = tuple(
        cell_id for cell_id in mesh_cells if by_id[cell_id][0] in selected_patches
    )
    output: dict[int, tuple[int, int, tuple[int, tuple[Point2, ...]]]] = {
        cell_id: (mesh_cells[cell_id][0], mesh_cells[cell_id][1], by_id[cell_id])
        for cell_id in rows
    }
    return (
        output,
        tuple(rows),
        tuple(int(by_id[cell_id][0]) for cell_id in rows),
        tuple(occurrence_by_id[cell_id] for cell_id in rows),
    )


def validate_source_entity_scope(
    query: SourceBoundaryQuery,
    feature_source: _SourceEntityScopes,
    dimension: int,
    entity_ids: ArrayLike,
    /,
) -> None:
    """Require a query to reproduce every authored entity/chart in a feature scope."""
    from ...meshing._scope import _SourceEntityScopes

    if not isinstance(query, SourceBoundaryQuery):
        raise TypeError("query must implement SourceBoundaryQuery.")
    if not isinstance(feature_source, _SourceEntityScopes):
        raise TypeError("feature_source must implement canonical source entity scopes.")
    if (query.source_id, query.source_revision) != (
        feature_source.source_id,
        feature_source.source_revision,
    ):
        raise ValueError(
            "Source query and authored feature scope have different identities."
        )
    requested = np.asarray(entity_ids)
    if requested.ndim != 1 or requested.dtype.kind not in "iu" or requested.size == 0:
        raise TypeError(
            "entity_ids must be a nonempty integer vector from the authored source scope."
        )
    requested = np.asarray(requested, dtype=np.int64)
    if np.any(requested < 0) or np.unique(requested).size != requested.size:
        raise ValueError("entity_ids must be unique nonnegative source-scope IDs.")
    available = np.asarray(feature_source.scope_entity_ids(dimension), dtype=np.int64)
    if not set(requested.tolist()) <= set(available.tolist()):
        raise ValueError(
            "Requested feature entities are absent from the authored source scope."
        )
    keys = tuple(
        feature_source.source_entity_key_for_scope(dimension, int(identifier))
        for identifier in requested
    )
    from .._curve_boundary import ParametricCurveBoundarySource

    if isinstance(query, ParametricCurveBoundarySource):
        if dimension == 1:
            query.validate_scope(
                feature_source,
                requested,
                tuple(path for _, path in keys),
            )
        elif dimension == 0:
            if not isinstance(feature_source, _CurvePointScopeOwner):
                raise TypeError(
                    "Curve feature source cannot validate authored endpoint bounds."
                )
            feature_source.validate_point_boundary_query(query, requested)
            query.require_current()
        else:
            raise ValueError(
                "Parametric curve source queries validate only endpoint or curve scopes."
            )
        return
    from ..reconstruction._boundary import ReconstructedTriangleBoundarySource

    if isinstance(query, ReconstructedTriangleBoundarySource):
        from .. import _source_fidelity as _fidelity_facade

        domain_query = _fidelity_facade._reconstructed_domain_query(query)
        domain = domain_query.domain
        if dimension == 2:
            requested_patches = {
                domain.resolve_entity_id(2, entity_id, occurrence_path=occurrence)
                for entity_id, occurrence in keys
            }
            if not requested_patches <= set(domain_query.patches):
                raise ValueError(
                    "Reconstructed source query omits a requested authored face."
                )
        elif dimension == 0:
            requested_corners = {
                domain.resolve_entity_id(0, entity_id, occurrence_path=occurrence)
                for entity_id, occurrence in keys
            }
            query_corners = _query_source_corner_rows(domain_query)
            if not requested_corners <= query_corners:
                raise ValueError(
                    "Reconstructed source query omits a requested authored source point."
                )
        else:
            raise ValueError(
                "Reconstructed source queries validate only point or face scopes."
            )
        return
    from .._mapped_reference_boundary import MappedReferenceBoundarySource
    from .._surface_source_support import SurfaceNativeRestrictionBoundarySource

    if isinstance(query, MappedReferenceBoundarySource):
        if dimension not in (0, 1, 2):
            raise ValueError(
                "Mapped root source queries validate only point, curve, and surface feature scopes."
            )
        query.require_current()
        requested_keys = set(keys)
        if dimension == 0:
            available_ids = np.asarray(
                query.authority.scope_entity_ids(0), dtype=np.int64
            )
            available_keys = {
                query.authority.source_entity_key_for_scope(0, int(identifier))
                for identifier in available_ids
            }
            if not requested_keys <= available_keys:
                raise ValueError(
                    "Mapped root query omits a requested authored source point."
                )
        else:
            actual_keys = set(query.selected_source_keys(dimension))
            if actual_keys != requested_keys:
                raise ValueError(
                    "Mapped root query omits or adds authored feature chart keys."
                )
        return
    from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

    if isinstance(query, PiecewiseLinearBoundarySource):
        if dimension != query.entity_dimension:
            raise ValueError(
                "PWL query dimension differs from the requested feature stratum."
            )
        if (query.source_id, query.source_revision) != (
            feature_source.source_id,
            feature_source.source_revision,
        ):
            raise ValueError(
                "PWL boundary query does not bind the requested source revision."
            )
        query.require_current()
        if set(query.selected_source_keys(dimension)) != set(keys):
            raise ValueError(
                "PWL boundary query omits or adds authored feature entity keys."
            )
        return

    if isinstance(
        query, (MeshingDomainBoundarySource, SurfaceNativeRestrictionBoundarySource)
    ):
        domain_query = _surface_query_root(query)
        domain = domain_query.domain
        if domain.source_id != feature_source.source_id or (
            domain.source_revision != feature_source.source_revision
        ):
            raise ValueError(
                "Meshing-domain query does not bind the requested source stratum."
            )
        if dimension == 2:
            expected_patches = {
                domain.resolve_entity_id(2, entity_id, occurrence_path=occurrence)
                for entity_id, occurrence in keys
            }
            if set(domain_query.patches) != expected_patches:
                raise ValueError(
                    "Meshing-domain query omits or adds requested authored faces."
                )
        elif dimension == 0:
            requested_corners = {
                domain.resolve_entity_id(0, entity_id, occurrence_path=occurrence)
                for entity_id, occurrence in keys
            }
            query_corners = _query_source_corner_rows(domain_query)
            if not requested_corners <= query_corners:
                raise ValueError(
                    "Meshing-domain query omits a requested authored source point."
                )
        else:
            raise ValueError(
                "Meshing-domain queries validate only point or face feature scopes."
            )
        query.require_current()
        return
    if isinstance(query, _AdaptiveImplicitBoundaryCarrier):
        if dimension != 2:
            raise ValueError(
                "Adaptive implicit source queries validate only their zero-set surface scope."
            )
        query.require_current()
        surface_key = source_entity_id(
            query.source_id, query.source_revision, "implicit-surface", "zero-set"
        )
        if set(keys) != {(surface_key, ())}:
            raise ValueError(
                "Adaptive implicit query scope must name exactly its zero-set entity."
            )
        return
    raise TypeError("No source-scope validator supports this query authority.")


@runtime_checkable
class _AdaptiveImplicitBoundaryCarrier(SourceBoundaryProjectionQuery, Protocol):
    @property
    def adaptive_source(self) -> AdaptiveImplicitBoundarySource: ...

    def require_current(self, /) -> None: ...


@runtime_checkable
class _CurvePointScopeOwner(Protocol):
    def validate_point_boundary_query(
        self,
        query: SourceBoundaryQuery,
        requested_point_ids: ArrayLike,
        /,
    ) -> None: ...


def _implicit_chart_id(
    source_id: str,
    source_revision: str,
    cell_key: tuple[int, int, int, int],
    root_edges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...],
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "adaptive-implicit-scaffold-triangle",
            "source": (source_id, source_revision),
            "cell_key": cell_key,
            "root_edges": root_edges,
        }
    )


def _rows_are_scaffold_triangles(
    mesh: CellMesh,
    witness: SourceBoundaryChartWitness,
    surface: AdaptiveImplicitSurface,
    scaffold_rows: Sequence[int],
    /,
) -> bool:
    """Whether every witnessed target face has exactly its scaffold triangle's corners."""
    scaffold = surface.mesh
    if scaffold is None:
        return False
    scaffold_points = np.asarray(scaffold.vertices, dtype=np.float64)
    scaffold_faces = np.asarray(scaffold.faces)
    coordinates = np.asarray(mesh.coordinates, dtype=np.float64)
    cells = _cell_global_rows(mesh)
    references = np.asarray(witness.target_reference_vertices, dtype=np.float64)
    block_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for row, scaffold_row in enumerate(scaffold_rows):
        located = cells.get(int(witness.cell_global_ids[row]))
        if located is None or not isinstance(located[2], CellBlock):
            return False
        block_index, cell_row, block = located
        cached = block_cache.get(block_index)
        if cached is None:
            cached = (
                np.asarray(
                    reference_cell_topology(block.cell_kind).vertices, dtype=np.float64
                ),
                np.asarray(block.vertices),
            )
            block_cache[block_index] = cached
        reference, block_vertices = cached
        cell_vertices = block_vertices[cell_row]
        corners: set[bytes] = set()
        for corner in references[row]:
            matches = np.flatnonzero(np.all(reference == corner[None, :], axis=1))
            if matches.size != 1:
                return False
            corners.add(coordinates[cell_vertices[int(matches[0])]].tobytes())
        expected = {
            scaffold_points[vertex].tobytes() for vertex in scaffold_faces[scaffold_row]
        }
        if corners != expected:
            return False
    return True


def _implicit_scaffold_banks(
    surface: AdaptiveImplicitSurface, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate the complete source banks without gathering all triangle gradients."""
    scaffold = surface.scaffold
    if (
        surface.cover is None
        or not surface.cover.certified
        or not surface.cover.complete
        or surface.evidence.unresolved_count != 0
        or np.any(scaffold.cell_issues)
        or np.any(scaffold.root_issues)
    ):
        raise ValueError(
            "Implicit source has no complete current certified scaffold/root cover."
        )
    root_lower = np.asarray(scaffold.root_endpoint_value_lower, dtype=np.float64)
    root_upper = np.asarray(scaffold.root_endpoint_value_upper, dtype=np.float64)
    if (
        root_lower.ndim != 2
        or root_lower.shape != root_upper.shape
        or root_lower.shape[1] != 2
    ):
        raise ValueError(
            "Implicit scaffold root endpoint banks must align by root and endpoint."
        )
    for start in range(0, len(root_lower), _IMPLICIT_WITNESS_BLOCK_ROWS):
        stop = start + _IMPLICIT_WITNESS_BLOCK_ROWS
        lower, upper = root_lower[start:stop], root_upper[start:stop]
        crosses = ((upper[:, 0] < 0.0) & (lower[:, 1] > 0.0)) | (
            (lower[:, 0] > 0.0) & (upper[:, 1] < 0.0)
        )
        if not np.all(crosses):
            raise ValueError(
                "Implicit scaffold contains a root bracket without strict opposite endpoint signs."
            )
    gradient_lower = np.asarray(scaffold.cell_gradient_lower, dtype=np.float64)
    gradient_upper = np.asarray(scaffold.cell_gradient_upper, dtype=np.float64)
    triangle_cells = np.asarray(scaffold.triangle_cell_rows, dtype=np.int64)
    if (
        gradient_lower.ndim != 2
        or gradient_lower.shape != gradient_upper.shape
        or triangle_cells.ndim != 1
        or np.min(triangle_cells, initial=0) < 0
        or np.max(triangle_cells, initial=-1) >= gradient_lower.shape[0]
    ):
        raise ValueError(
            "Implicit scaffold gradient and triangle-cell banks are malformed."
        )
    from ..implicit._adaptive_discovery import _ledger_crease_cells

    # A triangle cell needs a strict regular-gradient enclosure, except a
    # crease cell of a non-smooth field (`_ledger_crease_cells`): the chart
    # prover decides its faces from the branch ledger, and a face meeting the
    # crease takes the certified root-witness bound.
    for start in range(0, triangle_cells.size, _IMPLICIT_WITNESS_BLOCK_ROWS):
        rows = triangle_cells[start : start + _IMPLICIT_WITNESS_BLOCK_ROWS]
        irregular = np.unique(
            rows[
                ~np.any(
                    (gradient_lower[rows] > 0.0) | (gradient_upper[rows] < 0.0), axis=1
                )
            ]
        )
        if irregular.size:
            boxes = np.asarray(scaffold.cell_boxes, dtype=np.float64)[irregular]
            if not np.all(
                _ledger_crease_cells(surface.volume.bounds, boxes[:, 0], boxes[:, 1])
            ):
                raise ValueError(
                    "Implicit root chart cell lacks a strict regular-gradient enclosure."
                )
    cell_keys = np.asarray(scaffold.cell_indices, dtype=np.int64)
    if (
        cell_keys.ndim != 2
        or cell_keys.shape[1] != 4
        or np.max(triangle_cells, initial=-1) >= cell_keys.shape[0]
    ):
        raise ValueError(
            "Implicit scaffold root-cell keys must align with four-dimensional grid cells."
        )
    triangle_edges = np.asarray(scaffold.triangle_root_edge_rows, dtype=np.int64)
    root_edges = np.asarray(scaffold.root_edge_ids, dtype=np.int64)
    if (
        triangle_edges.shape != (triangle_cells.size, 3)
        or root_edges.ndim != 3
        or root_edges.shape[1:] != (2, 3)
        or np.min(triangle_edges, initial=0) < 0
        or np.max(triangle_edges, initial=-1) >= root_edges.shape[0]
    ):
        raise ValueError(
            "Implicit scaffold triangle/root-edge ancestry banks are malformed."
        )
    return cell_keys, triangle_cells, triangle_edges, root_edges


def _implicit_triangle_key(
    cell: np.ndarray, edges: np.ndarray, /
) -> _ImplicitTriangleKey:
    return (
        (int(cell[0]), int(cell[1]), int(cell[2]), int(cell[3])),
        (_root_edge_key(edges[0]), _root_edge_key(edges[1]), _root_edge_key(edges[2])),
    )


def _implicit_scaffold_triangle_rows(
    cell_keys: np.ndarray,
    triangle_cells: np.ndarray,
    triangle_edges: np.ndarray,
    root_edges: np.ndarray,
    witness_cells: np.ndarray,
    witness_edges: np.ndarray,
    /,
) -> tuple[tuple[_ImplicitTriangleKey, ...], tuple[int, ...]]:
    """Scan all source rows; retain exact ancestry only for requested chart keys."""
    from .._implicit_source_coverage import _integer_rows

    row_keys = tuple(
        _implicit_triangle_key(witness_cells[row], witness_edges[row])
        for row in range(len(witness_cells))
    )
    matches = dict.fromkeys(row_keys, -1)
    if not matches:
        return row_keys, ()
    requested_cells = np.unique(_integer_rows(witness_cells))
    for start in range(0, triangle_cells.size, _IMPLICIT_WITNESS_BLOCK_ROWS):
        cells = triangle_cells[start : start + _IMPLICIT_WITNESS_BLOCK_ROWS]
        keys = _integer_rows(cell_keys[cells])
        positions = np.searchsorted(requested_cells, keys)
        valid = positions < requested_cells.size
        positions = np.minimum(positions, requested_cells.size - 1)
        selected = np.flatnonzero(valid & (requested_cells[positions] == keys))
        for offset in selected:
            row = start + int(offset)
            key = _implicit_triangle_key(
                cell_keys[triangle_cells[row]], root_edges[triangle_edges[row]]
            )
            if key in matches:
                # Duplicate source keys remain ambiguous even across workset boundaries.
                matches[key] = row if matches[key] == -1 else -2
    return row_keys, tuple(matches[key] for key in row_keys)


def _validate_implicit_source_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SourceBoundaryChartWitness,
    /,
) -> None:
    from ..implicit._adaptive_discovery import AdaptiveImplicitBoundarySource

    if isinstance(source, AdaptiveImplicitBoundarySource):
        adaptive = source
    elif isinstance(source, _AdaptiveImplicitBoundaryCarrier):
        source.require_current()
        adaptive = source.adaptive_source
        if not isinstance(adaptive, AdaptiveImplicitBoundarySource):
            raise TypeError(
                "adaptive_source must retain AdaptiveImplicitBoundarySource authority."
            )
    else:
        raise TypeError(
            "Implicit chart witness requires an adaptive implicit boundary source."
        )
    adaptive.require_current()
    surface = adaptive.surface
    if (
        mesh.topological_dimension not in (2, 3)
        or mesh.ambient_dimension != 3
        or witness.chart_dimension != 2
        or witness.reference_dimension != mesh.topological_dimension
        or witness.source_query_id != adaptive.source_revision
    ):
        raise ValueError(
            "Implicit chart witness changes its source query or target dimension."
        )
    if (source.source_id, source.source_revision) != (
        witness.source_id,
        witness.source_revision,
    ) or adaptive.source_id != source.source_id:
        raise ValueError(
            "Implicit source chart keys are bound to a different source revision."
        )
    cell_keys, triangle_cells, triangle_edges, root_edges = _implicit_scaffold_banks(
        surface
    )
    witness_cell_keys = np.asarray(witness.implicit_cell_keys, dtype=np.int64)
    witness_root_edges = np.asarray(witness.implicit_root_edge_keys, dtype=np.int64)
    implicit_scope_key = source_entity_id(
        source.source_id,
        source.source_revision,
        "implicit-surface",
        "zero-set",
    )
    if (
        witness_cell_keys.shape != (len(witness.source_chart_ids), 4)
        or witness_root_edges.shape != (len(witness.source_chart_ids), 3, 2, 3)
        or witness.source_entity_ids
        != (implicit_scope_key,) * len(witness.source_chart_ids)
        or witness.occurrence_paths != tuple(() for _ in witness.source_chart_ids)
    ):
        raise ValueError(
            "Implicit chart witness omits or changes retained root-cell/piece ancestry."
        )
    # A row can name an exact oriented subchart of its root triangle. Its
    # physical map is still independently proved by the implicit-chart prover;
    # inheritance additionally requires exact parent correspondence and tiling.
    for tokens in dict.fromkeys(witness.source_parameter_rational_tokens):
        parameters = _exact_triangle2(
            tuple(
                tuple(
                    Fraction(numerator, denominator) for numerator, denominator in point
                )
                for point in tokens
            )
        )
        if _area2(parameters) <= 0 or any(
            first < 0 or second < 0 or first + second > 1 for first, second in parameters
        ):
            raise ValueError(
                "Implicit source parameters must be positively oriented root subcharts."
            )
    # A scaffold-carrier witness (every target face is its named scaffold
    # triangle) names every scaffold triangle exactly once. A remeshed
    # carrier's rows each name the existing scaffold triangle whose cell and
    # root edges seed their chart; repeats and omissions are then legitimate
    # and its boundary degree is proved by source coverage instead.
    row_keys, scaffold_rows = _implicit_scaffold_triangle_rows(
        cell_keys,
        triangle_cells,
        triangle_edges,
        root_edges,
        witness_cell_keys,
        witness_root_edges,
    )
    for row, (key, scaffold_row) in enumerate(zip(row_keys, scaffold_rows, strict=True)):
        if scaffold_row < 0:
            raise ValueError(
                "Implicit chart witness changes or duplicates an exact scaffold triangle."
            )
        if witness.source_chart_ids[row] != _implicit_chart_id(
            adaptive.source_id, adaptive.source_revision, key[0], key[1]
        ):
            raise ValueError(
                "Implicit source chart ID does not bind its root-triangle keys."
            )
    if _rows_are_scaffold_triangles(mesh, witness, surface, scaffold_rows):
        if len(set(row_keys)) != len(row_keys):
            raise ValueError(
                "Implicit chart witness changes or duplicates an exact scaffold triangle."
            )
        # Unique requested keys each name one source row, so equal counts prove full cover.
        if len(row_keys) != triangle_cells.size:
            raise ValueError(
                "Implicit chart witness omits possible source scaffold triangles."
            )
    target_entities = np.asarray(witness.entity_global_ids, dtype=np.int64)
    if np.unique(target_entities).size != target_entities.size:
        raise ValueError("Implicit source chart rows must bind distinct target entities.")
    _, _, target_orientation = _surface_target_chart_rows(
        mesh, geometry, None, witness, full_source=False
    )
    if _chart_orientation_vector(witness) != target_orientation:
        raise ValueError(
            "Implicit root chart changes the oriented target reference triangle."
        )


def _validate_surface_envelope_witness(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    source: SourceBoundaryQuery,
    witness: SurfaceEnvelopeDistanceWitness,
    /,
) -> None:
    from ..reconstruction._boundary import ReconstructedTriangleBoundarySource
    from ..reconstruction._envelope import envelope_reproduces

    if not isinstance(source, ReconstructedTriangleBoundarySource):
        raise TypeError(
            "Surface envelope distance evidence requires a reconstructed triangle source."
        )
    from .. import _source_fidelity as _fidelity_facade

    source_domain = _fidelity_facade._reconstructed_domain_query(source)
    if (
        witness.mesh_id != mesh.mesh_id
        or witness.geometry_id != cell_geometry_id(geometry)
        or witness.topology_id != mesh.topology_id
        or witness.source_id != source.source_id
        or witness.source_revision != source.source_revision
        or witness.source_query_id != source_domain.source_scope_id
    ):
        raise ValueError(
            "Surface envelope evidence is bound to different source, query, mesh, or geometry operands."
        )
    renewed = SurfaceEnvelopeDistanceWitness(
        mesh_id=witness.mesh_id,
        geometry_id=witness.geometry_id,
        topology_id=witness.topology_id,
        source_id=witness.source_id,
        source_revision=witness.source_revision,
        source_query_id=witness.source_query_id,
        offset=witness.offset,
        spacing=witness.spacing,
        certificate_spacing=witness.certificate_spacing,
        envelope_mode=witness.envelope_mode,
        bounds=np.asarray(witness.bounds),
        envelope_vertices=np.asarray(witness.envelope_vertices),
        envelope_triangles=np.asarray(witness.envelope_triangles),
        target_vertex_global_ids=np.asarray(witness.target_vertex_global_ids),
        target_facet_global_ids=np.asarray(witness.target_facet_global_ids),
        reproduction=witness.reproduction,
        derived_source=witness.derived_source,
        derived_witness=witness.derived_witness,
    )
    if renewed.witness_id != witness.witness_id:
        raise ValueError(
            "Surface envelope witness identity does not reproduce its retained arrays."
        )
    # The envelope is the kernel output in the witnessed mode (band-remeshed or
    # the unchanged extraction); a retained reproduction record counts only
    # for exactly this content.
    if not envelope_reproduces(
        source._vertices,
        source._faces,
        (witness.offset, witness.spacing, witness.certificate_spacing),
        witness.envelope_mode,
        witness.bounds,
        witness.envelope_vertices,
        witness.envelope_triangles,
        witness.reproduction,
    ):
        raise ValueError(
            "Surface envelope kernel bounds or PWL output do not reproduce from the retained source."
        )
    if mesh.topological_dimension != 3 or mesh.ambient_dimension != 3:
        raise ValueError(
            "Surface envelope fidelity requires a three-dimensional volume mesh."
        )
    cells = _cell_global_rows(mesh)
    facet_routes = _volume_boundary_facet_lookup(mesh)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    boundary_vertices: dict[int, tuple[int, ...]] = {}
    for (cell_id, local_facet), (facet_id, boundary) in facet_routes.items():
        if not boundary:
            continue
        found = cells.get(cell_id)
        if found is None:
            raise ValueError(
                "Envelope boundary facet ancestry names an absent target cell."
            )
        block_index, cell_row, block = found
        if not isinstance(block, CellBlock):
            raise TypeError(
                "Surface envelope boundary validation requires standard reference cells."
            )
        topology = reference_cell_topology(block.cell_kind)
        facets = topology.entities[2]
        if local_facet < 0 or local_facet >= len(facets):
            raise ValueError(
                "Envelope boundary facet ancestry leaves its target reference cell."
            )
        connectivity = np.asarray(block.vertices, dtype=np.int64)
        face_vertices = tuple(
            int(vertex_ids[int(connectivity[cell_row, int(local_vertex)])])
            for local_vertex in facets[local_facet]
        )
        if facet_id in boundary_vertices:
            raise ValueError("Target exterior facet identity is not unique.")
        boundary_vertices[facet_id] = face_vertices
    target_facet_ids = _integer_vector(witness.target_facet_global_ids)
    target_vertex_ids = _integer_vector(witness.target_vertex_global_ids)
    if set(boundary_vertices) != set(target_facet_ids):
        raise ValueError(
            "Envelope witness does not bind the complete target exterior-facet set."
        )
    if set(vertex for face in boundary_vertices.values() for vertex in face) != set(
        target_vertex_ids
    ):
        raise ValueError(
            "Envelope witness does not bind the complete target exterior-vertex set."
        )
    if witness.derived_source is not None:
        from .._piecewise_linear_boundary import PiecewiseLinearBoundarySource

        derived = witness.derived_source
        chart = witness.derived_witness
        if (
            chart is None
            or derived.entity_dimension != 2
            or not derived.is_full_scope
            or not np.array_equal(derived.domain.vertices, witness.envelope_vertices)
            or not np.array_equal(derived.domain.facets, witness.envelope_triangles)
        ):
            raise ValueError(
                "Derived source must be the complete reproduced envelope, with unchanged facet ancestry."
            )
        rebuilt = PiecewiseLinearBoundarySource(derived.owner, 2)
        if (
            derived.source_query_id != rebuilt.source_query_id
            or derived.chart_ids != rebuilt.chart_ids
            or derived.source_entity_keys != rebuilt.source_entity_keys
            or derived.source_occurrence_paths != rebuilt.source_occurrence_paths
            or not np.array_equal(derived.entity_ids, rebuilt.entity_ids)
            or not np.array_equal(derived.source_rows, rebuilt.source_rows)
        ):
            raise ValueError(
                "Derived source facet and chart ancestry does not reproduce."
            )
        if set(_integer_vector(chart.entity_global_ids)) != set(target_facet_ids):
            raise ValueError(
                "Derived charts must cover exactly the target exterior facets."
            )
        validate_source_fidelity_witness(mesh, geometry, derived, chart)
        return
    # Vertex coincidence proves a facet only when its actual coordinate map is affine.
    _target_boundary_triangles(mesh, geometry)
    target_points = _target_vertex_exact_coordinates(
        mesh, geometry, witness.target_vertex_global_ids
    )
    envelope_vertices = np.asarray(witness.envelope_vertices, dtype=np.float64)
    if envelope_vertices.shape != (len(target_points), 3):
        raise ValueError(
            "Envelope witness vertex coordinates do not align with target ancestry."
        )
    for row in range(len(target_points)):
        envelope_point = envelope_vertices[row]
        expected = (
            Fraction.from_float(float(envelope_point[0])),
            Fraction.from_float(float(envelope_point[1])),
            Fraction.from_float(float(envelope_point[2])),
        )
        if target_points[row] != expected:
            raise ValueError(
                "Target CellGeometrySpec boundary vertices differ from the kernel envelope surface."
            )
    triangles = np.asarray(witness.envelope_triangles, dtype=np.int64)
    if triangles.shape != (len(target_facet_ids), 3):
        raise ValueError(
            "Envelope witness triangle bank does not align with target facets."
        )
    for row in range(triangles.shape[0]):
        triangle = triangles[row]
        facet_id = int(target_facet_ids[row])
        expected_vertices = (
            int(target_vertex_ids[int(triangle[0])]),
            int(target_vertex_ids[int(triangle[1])]),
            int(target_vertex_ids[int(triangle[2])]),
        )
        if set(expected_vertices) != set(boundary_vertices[facet_id]):
            raise ValueError(
                "Target boundary facet vertex ancestry differs from its envelope triangle."
            )
