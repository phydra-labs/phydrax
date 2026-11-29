#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Global embedding certificate, periodic traces, and proof orchestration."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import (
    final,
    NoReturn,
    Protocol,
    runtime_checkable,
    SupportsIndex,
    TYPE_CHECKING,
)

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization._cell_geometry import (
    _coordinate_coefficient_identity,
    CellGeometrySpec,
)
from ...discretization._cell_geometry_validity import (
    affine_tetrahedra,
    cell_geometry_id,
    CellValidityCertificate,
    CellValidityStatus,
    certify_cell_geometry_validity,
    ComputedCellValidity,
    ValidatedCellValidityParent,
)
from ...discretization._cell_mesh import CellMesh
from ...discretization._coordinate_enclosure import (
    add,
    compose_expression,
    constant,
    Expression,
    expression_equal,
    linear_combinations,
)
from ...discretization._exact_algebraic_geometry import ExactScalar, RadicalElement
from ...discretization._periodic_topology import PeriodicMeshTopology
from ...discretization._reference_cell import reference_cell_topology
from ...discretization.fem._reference import _EQUISPACED_CUBIC, FiniteElementSpec
from .._boundary_degree_embedding import build_oriented_boundary, prove_radial_boundary
from .._embedding_cells import (
    _iter_embedding_cells,
    EmbeddingCell,
    prepare_embedding_cells,
    UnsupportedEmbeddingMap,
)
from .._embedding_state import (
    CoordinateMapScope,
    EmbeddingCounts,
    EmbeddingState,
    MeshCertificateFinding,
    MeshEmbeddingWitness,
    PeriodicAffineTorusDegreeEvidence,
    PeriodicMappedTorusDegreeEvidence,
    PeriodicRestrictionPartitionEvidence,
)
from .._mapped_embedding import prove_mapped_cells_injective
from .._mesh_certificates import (
    certificate_status,
    MeshCertificateBinding,
    MeshCertificateStatus,
)
from .._nested_restriction_embedding import (
    certify_nested_restriction_embedding,
    NestedRestrictionEmbeddingEvidence,
    NestedRestrictionPremise,
)
from .._periodic_restriction import (
    certify_periodic_restriction_partition,
    PeriodicRestrictionPremise,
)
from .._reference_chain_embedding import (
    certify_reference_chain_embedding,
    ReferenceChainEmbeddingCertificate,
)
from ._contacts import _nonperiodic_contacts, _periodic_contacts
from ._separation import _shared_vertex_findings
from ._strata import _junction_ids, _periodic_input, cell_global_ids


if TYPE_CHECKING:
    from .._tetrahedral_degree import TetrahedralDegreeProof


@dataclass(frozen=True, slots=True)
class _ProofOutcome:
    findings: tuple[MeshCertificateFinding, ...]
    checks: tuple[str, ...]
    counts: EmbeddingCounts
    witnesses: tuple[MeshEmbeddingWitness, ...]
    periodic_affine_degree: PeriodicAffineTorusDegreeEvidence | None = None
    periodic_restriction: PeriodicRestrictionPartitionEvidence | None = None
    periodic_mapped_degree: PeriodicMappedTorusDegreeEvidence | None = None


@final
class GlobalEmbeddingCertificate(StrictModule, NonTrainableState):
    """Computed global embedding theorem bound to its actual immutable inputs."""

    binding: MeshCertificateBinding
    validity: CellValidityCertificate
    status: MeshCertificateStatus
    findings: tuple[MeshCertificateFinding, ...]
    evaluated_checks: tuple[str, ...]
    counts: EmbeddingCounts
    witnesses: tuple[MeshEmbeddingWitness, ...]
    periodic: PeriodicMeshTopology | None
    periodic_affine_degree: PeriodicAffineTorusDegreeEvidence | None
    periodic_restriction: PeriodicRestrictionPartitionEvidence | None
    periodic_restriction_premise: PeriodicRestrictionPremise | None
    periodic_mapped_degree: PeriodicMappedTorusDegreeEvidence | None
    nested_restriction: NestedRestrictionEmbeddingEvidence | None
    nested_restriction_premise: NestedRestrictionPremise | None
    certificate_id: str

    def __init__(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        validity: CellValidityCertificate,
        /,
        *,
        junction_vertices: ArrayLike | None = None,
        periodic: PeriodicMeshTopology | None = None,
        periodic_restriction: PeriodicRestrictionPremise | None = None,
        nested_restriction: NestedRestrictionPremise | None = None,
        validated_validity: ComputedCellValidity
        | ValidatedCellValidityParent
        | None = None,
        tetrahedral_degree: bool = False,
    ) -> None:
        """Compute every proof obligation from inputs; no caller-supplied verdict exists.

        ``nested_restriction`` offers the nested-restriction theorem of
        :mod:`._nested_restriction_embedding`: when its exact premises hold,
        the target follows from the source certificate it carries; otherwise
        every obligation is proved here from scratch.
        ``tetrahedral_degree`` offers the exact native degree theorem of
        :mod:`._tetrahedral_degree` for nonperiodic affine tetrahedra without
        declared junctions: when it decides (certified or violated) the
        certificate records the check ``tetrahedral_degree`` and its findings;
        when the mesh is outside the theorem or it is unresolved, the exact
        cell-contact proof runs instead.
        """
        if not isinstance(mesh, CellMesh) or not isinstance(geometry, CellGeometrySpec):
            raise TypeError(
                "Global embedding requires CellMesh and CellGeometrySpec inputs."
            )
        if type(validity) is not CellValidityCertificate:
            raise TypeError("validity must be a CellValidityCertificate.")
        if validated_validity is None:
            validity.revalidate(geometry, mesh=mesh)
        elif type(validated_validity) in (
            ComputedCellValidity,
            ValidatedCellValidityParent,
        ):
            validated_validity.require(geometry, mesh, validity)
        else:
            raise TypeError(
                "validated_validity must be a computed or replayed host proof."
            )
        junctions = _junction_ids(mesh, junction_vertices)
        periodic_topology = _periodic_input(mesh, periodic)
        if periodic_restriction is not None:
            if not isinstance(periodic_restriction, PeriodicRestrictionPremise):
                raise TypeError(
                    "periodic_restriction must be PeriodicRestrictionPremise or None."
                )
            if periodic_topology is None:
                raise ValueError(
                    "A periodic restriction premise requires a periodic target mesh."
                )
            transition = periodic_restriction.transition
            if transition is None:
                raise ValueError(
                    "A periodic restriction premise must retain an exact cell transition."
                )
            transition.require_bound(
                periodic_restriction.source_mesh,
                periodic_restriction.source_geometry,
                mesh,
                geometry,
            )
        nested_evidence: NestedRestrictionEmbeddingEvidence | None = None
        if nested_restriction is not None:
            if not isinstance(nested_restriction, NestedRestrictionPremise):
                raise TypeError(
                    "nested_restriction must be NestedRestrictionPremise or None."
                )
            if periodic_topology is not None or periodic_restriction is not None:
                raise ValueError(
                    "A nested restriction premise answers nonperiodic targets only."
                )
            nested_evidence = certify_nested_restriction_embedding(
                mesh, geometry, validity, nested_restriction
            )
            source_binding = nested_restriction.source_embedding.binding
            if (
                nested_evidence is not None
                and source_binding.coordinate_scope != "affine"
                and nested_evidence.parent_count
                != len(cell_global_ids(nested_restriction.source_mesh))
            ):
                # A mapped source binds a mapped target only when every
                # (some non-affine) source cell bears target cells.
                nested_evidence = None
        degree: TetrahedralDegreeProof | None = None
        if nested_evidence is None and tetrahedral_degree:
            # The native theorem is requested explicitly; other proofs never
            # load the native library.
            from .._tetrahedral_degree import prove_tetrahedral_embedding

            tetrahedra = (
                affine_tetrahedra(mesh, geometry)
                if validity.all_certified
                and not junctions
                and periodic_topology is None
                and periodic_restriction is None
                else None
            )
            if tetrahedra is not None:
                degree = prove_tetrahedral_embedding(mesh, tetrahedra)
                if degree.status == "unresolved":
                    degree = None
        if nested_evidence is not None:
            if nested_restriction is None:
                raise RuntimeError(
                    "Nested restriction evidence requires a nested restriction premise."
                )
            # Affine reparametrization keeps each cell map's degree, so the
            # target's coordinate scope is the source's.
            binding = MeshCertificateBinding(
                mesh,
                geometry,
                nested_restriction.source_embedding.binding.coordinate_scope,
                junction_vertices=junctions,
            )
            outcome = _nested_restriction_outcome(
                mesh, validity, binding, nested_restriction, nested_evidence
            )
        elif degree is not None:
            binding = MeshCertificateBinding(
                mesh, geometry, "affine", junction_vertices=junctions
            )
            cell_count = len(cell_global_ids(mesh))
            outcome = _ProofOutcome(
                degree.findings,
                ("cell_validity", "tetrahedral_degree"),
                EmbeddingCounts(
                    cell_count=cell_count,
                    source_bound_count=cell_count,
                    boundary_facet_count=degree.boundary_facet_count,
                    shell_count=degree.shell_count,
                ),
                (),
            )
        else:
            prepared_cells: tuple[EmbeddingCell, ...] | None = None
            map_error: Exception | None = None
            if validity.all_certified:
                try:
                    prepared_cells = prepare_embedding_cells(mesh, geometry)
                except (ValueError, ZeroDivisionError) as error:
                    map_error = error
            scope: CoordinateMapScope = (
                "affine"
                if prepared_cells is not None
                and all(cell.affine or not cell.coordinates for cell in prepared_cells)
                else "mapped"
            )
            binding = MeshCertificateBinding(
                mesh, geometry, scope, junction_vertices=junctions
            )
            outcome = _proof(
                mesh,
                geometry,
                validity,
                binding,
                prepared_cells,
                map_error,
                periodic=periodic_topology,
                periodic_restriction=periodic_restriction,
            )
        degree_checks = {
            "periodic_affine_torus_manifold",
            "periodic_affine_torus_trace",
            "periodic_affine_torus_orientation",
            "periodic_affine_torus_degree_one",
        }
        degree_evidence = outcome.periodic_affine_degree
        if degree_evidence is not None:
            if (
                periodic_topology is None
                or (
                    degree_evidence.mesh_id,
                    degree_evidence.geometry_id,
                    degree_evidence.periodic_topology_id,
                )
                != (
                    mesh.mesh_id,
                    validity.geometry_id,
                    periodic_topology.periodic_topology_id,
                )
                or not degree_checks <= set(outcome.checks)
            ):
                raise ValueError(
                    "Periodic affine degree evidence must bind the current mesh, geometry, topology, and all theorem checks."
                )
            PeriodicAffineTorusDegreeEvidence.from_stored_fields(degree_evidence)
        elif (
            not outcome.findings and "periodic_affine_torus_degree_one" in outcome.checks
        ):
            raise ValueError(
                "A successful periodic affine degree route must retain its exact evidence."
            )
        restriction_checks = {
            "periodic_restriction_source_embedding",
            "periodic_restriction_parent_partition",
            "periodic_restriction_boundary_subdivision",
        }
        restriction_evidence = outcome.periodic_restriction
        if restriction_evidence is not None:
            if (
                periodic_topology is None
                or periodic_restriction is None
                or (
                    restriction_evidence.mesh_id,
                    restriction_evidence.geometry_id,
                    restriction_evidence.periodic_topology_id,
                    restriction_evidence.validity_certificate_id,
                    restriction_evidence.source_mesh_id,
                    restriction_evidence.source_geometry_id,
                    restriction_evidence.source_validity_certificate_id,
                    restriction_evidence.source_embedding_certificate_id,
                )
                != (
                    mesh.mesh_id,
                    validity.geometry_id,
                    periodic_topology.periodic_topology_id,
                    validity.certificate_id,
                    periodic_restriction.source_mesh.mesh_id,
                    periodic_restriction.source_validity.geometry_id,
                    periodic_restriction.source_validity.certificate_id,
                    periodic_restriction.source_embedding.certificate_id,
                )
                or not restriction_checks <= set(outcome.checks)
            ):
                raise ValueError(
                    "Periodic restriction evidence must bind the current target, source proof, topology, and all theorem checks."
                )
            PeriodicRestrictionPartitionEvidence.from_stored_fields(restriction_evidence)
        elif (
            not outcome.findings
            and "periodic_restriction_parent_partition" in outcome.checks
        ):
            raise ValueError(
                "A successful periodic restriction route must retain exact partition evidence."
            )
        mapped_degree_checks = {
            "periodic_mapped_torus_manifold",
            "periodic_mapped_torus_trace",
            "periodic_mapped_torus_orientation",
            "periodic_mapped_torus_degree_one",
        }
        mapped_degree_evidence = outcome.periodic_mapped_degree
        if mapped_degree_evidence is not None:
            if (
                periodic_topology is None
                or (
                    mapped_degree_evidence.mesh_id,
                    mapped_degree_evidence.geometry_id,
                    mapped_degree_evidence.periodic_topology_id,
                    mapped_degree_evidence.validity_certificate_id,
                )
                != (
                    mesh.mesh_id,
                    validity.geometry_id,
                    periodic_topology.periodic_topology_id,
                    validity.certificate_id,
                )
                or not mapped_degree_checks <= set(outcome.checks)
            ):
                raise ValueError(
                    "Mapped periodic degree evidence must bind the current mesh, geometry, topology, validity and all theorem checks."
                )
            PeriodicMappedTorusDegreeEvidence.from_stored_fields(mapped_degree_evidence)
        elif (
            not outcome.findings and "periodic_mapped_torus_degree_one" in outcome.checks
        ):
            raise ValueError(
                "A successful mapped periodic degree route must retain its exact evidence."
            )
        findings = outcome.findings
        self.binding = binding
        self.validity = validity
        self.status = certificate_status(findings)
        self.findings = findings
        self.evaluated_checks = outcome.checks
        self.counts = outcome.counts
        self.witnesses = outcome.witnesses
        self.periodic_affine_degree = outcome.periodic_affine_degree
        self.periodic_restriction = restriction_evidence
        self.periodic_restriction_premise = (
            periodic_restriction if restriction_evidence is not None else None
        )
        self.periodic = periodic_topology
        self.periodic_mapped_degree = mapped_degree_evidence
        self.nested_restriction = nested_evidence
        self.nested_restriction_premise = (
            nested_restriction if nested_evidence is not None else None
        )
        identity = {
            "kind": "global-embedding-certificate",
            "binding": binding.binding_id,
            "validity": validity.certificate_id,
            "status": self.status,
            "findings": tuple(value.finding_id for value in findings),
            "checks": self.evaluated_checks,
            "inventory": (
                self.counts.cell_count,
                self.counts.source_bound_count,
                self.counts.boundary_facet_count,
                self.counts.shell_count,
            ),
            "witnesses": tuple(value.witness_id for value in self.witnesses),
            "periodic": (
                None
                if periodic_topology is None
                else periodic_topology.periodic_topology_id
            ),
        }
        if self.periodic_affine_degree is not None:
            identity["periodic_affine_degree"] = self.periodic_affine_degree.evidence_id
        if self.periodic_restriction is not None:
            identity["periodic_restriction"] = self.periodic_restriction.evidence_id
        if self.periodic_mapped_degree is not None:
            identity["periodic_mapped_degree"] = self.periodic_mapped_degree.evidence_id
        if self.nested_restriction is not None:
            identity["nested_restriction"] = self.nested_restriction.evidence_id
        self.certificate_id = canonical_fingerprint(identity)

    @property
    def validity_certificate_id(self) -> str:
        return self.validity.certificate_id

    @property
    def cell_count(self) -> int:
        return self.counts.cell_count

    @property
    def source_bound_count(self) -> int:
        return self.counts.source_bound_count

    @property
    def boundary_facet_count(self) -> int:
        return self.counts.boundary_facet_count

    @property
    def shell_count(self) -> int:
        return self.counts.shell_count

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        /,
        *,
        validity: CellValidityCertificate | None = None,
    ) -> None:
        """Require the retained immutable proof to bind the current scientific inputs."""
        self.binding.require(mesh, geometry)
        local = self.validity if validity is None else validity
        local.require_bound(geometry, mesh=mesh)
        if local.certificate_id != self.validity_certificate_id:
            raise ValueError(
                "Global embedding certificate must retain the current local-validity proof."
            )
        current_periodic = _periodic_input(mesh, self.periodic)
        if (
            None if current_periodic is None else current_periodic.periodic_topology_id
        ) != (None if self.periodic is None else self.periodic.periodic_topology_id):
            raise ValueError(
                "Global embedding periodic topology must match its retained proof input."
            )
        if (self.periodic_restriction is None) != (
            self.periodic_restriction_premise is None
        ):
            raise ValueError(
                "Global embedding periodic restriction proof must retain its current transition premise."
            )

    def require_inputs(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        validity: CellValidityCertificate,
        /,
        *,
        junction_vertices: ArrayLike | None = None,
    ) -> None:
        """Require this computed proof to be the one these inputs determine.

        The theorem is a deterministic function of the mesh, coordinate map,
        local-validity proof, junction set and periodic premises. When every
        content identity equals the bound one, a consumer may reuse this
        in-hand certificate instead of recomputing it; nothing is looked up.
        """
        if type(validity) is not CellValidityCertificate:
            raise TypeError("validity must be CellValidityCertificate.")
        self.require_current(mesh, geometry, validity=validity)
        if self.binding.junction_vertices != _junction_ids(mesh, junction_vertices):
            raise ValueError(
                "Global embedding certificate binds another declared junction set."
            )
        if self.periodic_restriction_premise is not None:
            raise ValueError(
                "A periodic-restriction embedding proof answers a different premise set."
            )
        if self.nested_restriction_premise is not None:
            raise ValueError(
                "A nested-restriction embedding proof answers a different premise set."
            )

    @classmethod
    def from_stored_fields(
        cls, value: GlobalEmbeddingCertificate, /
    ) -> GlobalEmbeddingCertificate:
        """Restore by recomputing local validity and every global proof obligation."""
        if type(value) is not cls:
            raise TypeError(
                "Stored global embedding must be a GlobalEmbeddingCertificate."
            )
        value.binding.require(value.binding.mesh, value.binding.geometry)
        # The computing constructor below independently renews local validity.
        if value.nested_restriction_premise is not None:
            premise = value.nested_restriction_premise
            cls.from_stored_fields(premise.source_embedding)
            type(premise.transition).from_stored_fields(premise.transition)
        if value.periodic_affine_degree is not None:
            PeriodicAffineTorusDegreeEvidence.from_stored_fields(
                value.periodic_affine_degree
            )
        if value.periodic_restriction is not None:
            PeriodicRestrictionPartitionEvidence.from_stored_fields(
                value.periodic_restriction
            )
        if value.periodic_mapped_degree is not None:
            PeriodicMappedTorusDegreeEvidence.from_stored_fields(
                value.periodic_mapped_degree
            )
        rebuilt = certify_global_embedding(
            value.binding.mesh,
            value.binding.geometry,
            value.validity,
            junction_vertices=value.binding.junction_vertices,
            periodic=value.periodic,
            periodic_restriction=value.periodic_restriction_premise,
            nested_restriction=value.nested_restriction_premise,
            tetrahedral_degree="tetrahedral_degree" in value.evaluated_checks,
        )
        from .._mesh_certificates import _same_tree_content

        if (
            rebuilt.certificate_id != value.certificate_id
            or not _same_tree_content(rebuilt.status, value.status)
            or not _same_tree_content(rebuilt.findings, value.findings)
            or not _same_tree_content(rebuilt.evaluated_checks, value.evaluated_checks)
            or not _same_tree_content(rebuilt.counts, value.counts)
            or not _same_tree_content(rebuilt.witnesses, value.witnesses)
            or rebuilt.nested_restriction != value.nested_restriction
            or (
                None
                if rebuilt.periodic_affine_degree is None
                else rebuilt.periodic_affine_degree.evidence_id
            )
            != (
                None
                if value.periodic_affine_degree is None
                else value.periodic_affine_degree.evidence_id
            )
            or (
                None
                if rebuilt.periodic_restriction is None
                else rebuilt.periodic_restriction.evidence_id
            )
            != (
                None
                if value.periodic_restriction is None
                else value.periodic_restriction.evidence_id
            )
            or (
                None
                if rebuilt.periodic_mapped_degree is None
                else rebuilt.periodic_mapped_degree.evidence_id
            )
            != (
                None
                if value.periodic_mapped_degree is None
                else value.periodic_mapped_degree.evidence_id
            )
        ):
            raise ValueError(
                "Stored global embedding fields do not reproduce their mathematical proof."
            )
        return rebuilt


def _cell_map_findings(
    cells: tuple[EmbeddingCell, ...],
    /,
    *,
    binding: MeshCertificateBinding,
    owing: NDArray[np.bool_] | None = None,
) -> tuple[list[MeshCertificateFinding], list[MeshEmbeddingWitness], set[int]]:
    """Prove mapped cells injective; ``owing`` selects the cells that owe a proof."""
    findings: list[MeshCertificateFinding] = []
    witnesses: list[MeshEmbeddingWitness] = []
    expressions: list[str] = []
    injective_cells: set[int] = set()
    selected = tuple(
        (index, cell)
        for index, cell in enumerate(cells)
        if not cell.affine and cell.coordinates and (owing is None or owing[index])
    )
    proofs = prove_mapped_cells_injective(tuple(cell for _, cell in selected))
    for (index, cell), proof in zip(selected, proofs, strict=True):
        if isinstance(proof, (ValueError, ZeroDivisionError)):
            witness = None
            detail = str(proof)
        else:
            witness = proof
            detail = "Exact projected-Jacobian positivity was not decided by the available Bernstein controls."
        if witness is None:
            findings.append(
                MeshCertificateFinding(
                    "mapped_cell_injectivity",
                    "unresolved",
                    "cell",
                    (cell.global_id,),
                    detail=detail,
                )
            )
        else:
            injective_cells.add(index)
            projection_matrix = tuple(
                tuple(_coordinate_coefficient_identity(value) for value in row)
                for row in witness.projection_matrix
            )
            expressions.append(
                f"cell:{cell.global_id}:projection_rows:{witness.projection_rows}:"
                f"projection_matrix:{projection_matrix}:"
                f"control_digests:{witness.principal_minor_controls}"
                + (
                    f":denominator_control_digests:{witness.denominator_controls}"
                    if witness.denominator_controls
                    else ""
                )
            )
    if expressions:
        witnesses.append(
            MeshEmbeddingWitness(
                "mapped_cell_injective",
                (binding.binding_id,),
                tuple(
                    cell.global_id
                    for index, cell in enumerate(cells)
                    if not cell.affine
                    and cell.coordinates
                    and (owing is None or owing[index])
                ),
                tuple(expressions),
            )
        )
    return findings, witnesses, injective_cells


# Integers beyond this many bits exceed Python's decimal conversion limit
# (4300 digits); their identity text is hexadecimal instead.
_DECIMAL_IDENTITY_BITS = 14000


def _shell_measure_identity(value: ExactScalar, /) -> object:
    """The exact identity of a shell measure, printable at any size."""
    if isinstance(value, Fraction) and (
        max(value.numerator.bit_length(), value.denominator.bit_length())
        > _DECIMAL_IDENTITY_BITS
    ):
        return ("rational-hex", f"{value.numerator:#x}", f"{value.denominator:#x}")
    return _coordinate_coefficient_identity(value)


def _boundary_findings(
    mesh: CellMesh,
    cells: tuple[EmbeddingCell, ...],
    /,
    *,
    prove_radial: bool,
) -> tuple[
    list[MeshCertificateFinding], int, int, list[str], str | None, tuple[int, ...] | None
]:
    """Oriented-boundary findings, inventory, proof values and degree premises.

    The fifth value names a complete exterior degree-one theorem for an
    embedded planar, fan-triangulated, or radially projected shell. The last
    value lists the exterior-facet cell rows of a single closed manifold
    shell when exterior embedding is still owed.
    """
    if (
        mesh.topological_dimension != 3
        or mesh.ambient_dimension != 3
        or not cells
        or any(cell.kind == "polygon" for cell in cells)
    ):
        return [], 0, 0, [], None, None
    boundary = build_oriented_boundary(mesh, cells)
    unresolved_checks = {
        "boundary_degree_dimension",
        "boundary_degree_ray_unresolved",
        "boundary_empty",
        "boundary_facet_preparation",
        "curved_volume_boundary",
        "interior_trace_unresolved",
        "missing_facet_identity",
        "nonaffine_exterior_facet",
        "nonmanifold_boundary_ridge",
        "nonmanifold_boundary_vertex_link",
        "nonmanifold_volume_edge_link",
        "nonmanifold_volume_vertex_link",
        "unsupported_boundary_facet",
    }
    findings = [
        MeshCertificateFinding(
            finding.check,
            "violated"
            if boundary.status == "violated" and finding.check not in unresolved_checks
            else "unresolved",
            "facet",
            finding.entity_ids,
            detail=finding.detail,
        )
        for finding in boundary.findings
    ]
    # Boundary degree is optional when exact cell-contact proofs suffice; retain
    # boundary findings here only when they certify a contradiction.
    if boundary.status != "violated":
        findings = []
    values = []
    if boundary.status == "certified":
        values.extend(
            (
                f"shell_measures:{tuple(_shell_measure_identity(value) for value in boundary.shell_signed_measures)}",
                f"exterior_degrees:{boundary.shell_degrees}",
            )
        )
        values.extend(
            f"exterior_face_image:{face.facet_id}:vertices:{face.vertex_ids}:"
            f"map_evidence:{face.map_evidence}"
            for face in boundary.faces
        )
    degree_route: str | None = None
    if boundary.boundary_degree_one:
        # A fan face triangle carries the synthetic negative center identity.
        fan = any(min(triangle.vertex_ids) < 0 for triangle in boundary.triangles)
        degree_route = (
            "embedded_fan_exterior_boundary"
            if fan
            else "embedded_planar_exterior_boundary"
        )
        facets = tuple(sorted(face.facet_id for face in boundary.faces))
        values.extend(
            (
                "boundary_degree_one:single-connected-source-component",
                "boundary_topology:one-embedded-closed-shell",
                f"exterior_fan_embedded_facets:{facets}"
                if fan
                else f"exterior_planar_embedded_facets:{facets}",
                f"embedded_exterior_triangles:{len(boundary.triangles)}",
            )
        )
    elif prove_radial and (radial := prove_radial_boundary(boundary, cells)) is not None:
        degree_route = "embedded_radial_exterior_boundary"
        values.extend(radial)
    return (
        findings,
        len(boundary.faces),
        len(boundary.shell_face_indices),
        values,
        degree_route,
        boundary.exterior_cells
        if boundary.single_shell_topology and degree_route is None
        else None,
    )


@runtime_checkable
class _ParentGeometrySourceMap(Protocol):
    @property
    def source_mesh(self) -> CellMesh: ...

    @property
    def source_geometry(self) -> CellGeometrySpec: ...


@runtime_checkable
class _TargetMeshBoundSourceMap(Protocol):
    @property
    def target_mesh_id(self) -> str: ...


@runtime_checkable
class _TargetTopologyBoundSourceMap(Protocol):
    @property
    def target_topology_id(self) -> str: ...


def _reference_chain_replay(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    /,
) -> tuple[ReferenceChainEmbeddingCertificate, GlobalEmbeddingCertificate] | None:
    source_map = geometry.source_map
    restriction = geometry.restriction_source
    if source_map is None or restriction is None:
        return None
    if not isinstance(source_map, _ParentGeometrySourceMap):
        return None
    parent_mesh = source_map.source_mesh
    parent_geometry = source_map.source_geometry
    if not isinstance(parent_mesh, CellMesh) or not isinstance(
        parent_geometry, CellGeometrySpec
    ):
        return None
    target_mesh_id = (
        source_map.target_mesh_id
        if isinstance(source_map, _TargetMeshBoundSourceMap)
        else mesh.mesh_id
    )
    target_topology_id = (
        source_map.target_topology_id
        if isinstance(source_map, _TargetTopologyBoundSourceMap)
        else mesh.topology_id
    )
    if target_mesh_id != mesh.mesh_id or target_topology_id != mesh.topology_id:
        return None
    try:
        parent_validity = certify_cell_geometry_validity(
            parent_geometry, mesh=parent_mesh
        )
        parent_embedding = certify_global_embedding(
            parent_mesh, parent_geometry, parent_validity
        )
        reference_maps = restriction.block_parent_reference_maps
        chain = certify_reference_chain_embedding(
            parent_mesh,
            parent_geometry,
            mesh,
            geometry,
            reference_maps,
            parent_embedding,
        )
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None
    return chain, parent_embedding


def _boundary_inventory(cells: tuple[EmbeddingCell, ...], /) -> tuple[int, int]:
    face_counts: dict[frozenset[int], int] = defaultdict(int)
    face_loops: dict[frozenset[int], tuple[int, ...]] = {}
    for cell in cells:
        for route in reference_cell_topology(cell.kind).entities[2]:
            loop = tuple(cell.vertex_ids[int(index)] for index in route)
            key = frozenset(loop)
            face_counts[key] += 1
            face_loops.setdefault(key, loop)
    boundary_faces = tuple(
        face_loops[key] for key, count in face_counts.items() if count == 1
    )
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_index, loop in enumerate(boundary_faces):
        for left, right in zip(loop, (*loop[1:], loop[0]), strict=True):
            edge_faces[(left, right) if left < right else (right, left)].append(
                face_index
            )
    adjacency: list[set[int]] = [set() for _ in boundary_faces]
    for incident in edge_faces.values():
        for first, second in combinations(incident, 2):
            adjacency[first].add(second)
            adjacency[second].add(first)
    visited: set[int] = set()
    shell_count = 0
    for root in range(len(boundary_faces)):
        if root in visited:
            continue
        shell_count += 1
        visited.add(root)
        queue = [root]
        while queue:
            current = queue.pop()
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
    return len(boundary_faces), shell_count


def _reference_chain_exact_values(
    chain: ReferenceChainEmbeddingCertificate, /
) -> tuple[str, ...]:
    values = [
        f"reference_chain_certificate:{chain.certificate_id}",
        f"reference_chain_map_bank:{chain.reference_map_bank_id}",
        f"reference_chain_parent_embedding:{chain.parent_embedding_id}",
        f"reference_chain_parent:{chain.parent_mesh_id}:"
        f"{chain.parent_topology_id}:{chain.parent_geometry_id}",
        f"reference_chain_target:{chain.target_mesh_id}:"
        f"{chain.target_topology_id}:{chain.target_geometry_id}",
        f"reference_chain_parent_count:{len(chain.premises)}",
    ]
    for parent in chain.premises:
        values.append(
            f"reference_chain_parent:{parent.parent_cell_id}:"
            f"targets:{parent.target_cell_ids}:degree:{parent.oriented_degree}:"
            f"premise:{parent.premise_id}"
        )
        values.extend(
            f"reference_chain_chart:{parent.parent_cell_id}:{chart.target_cell_id}:"
            f"jacobian_sign:{chart.jacobian_sign}:"
            f"bernstein:{chart.jacobian_bernstein_controls}:"
            f"composition:{chart.composition_id}"
            for chart in parent.charts
        )
        values.extend(
            f"reference_chain_internal_face:{parent.parent_cell_id}:"
            f"vertices:{face.target_face_vertex_ids}:cells:{face.target_cell_ids}:"
            f"orientations:{face.orientation_signs}:trace:{face.trace_id}"
            for face in parent.internal_faces
        )
        values.extend(
            f"reference_chain_boundary_face:{parent.parent_cell_id}:"
            f"facet:{face.parent_facet_index}:vertices:{face.target_face_vertex_ids}:"
            f"area:{face.projected_area}:bernstein:{face.face_jacobian_bernstein_controls}:"
            f"trace:{face.trace_id}"
            for face in parent.boundary_faces
        )
        values.extend(
            f"reference_chain_boundary_chain:{parent.parent_cell_id}:"
            f"facet:{facet.parent_facet_index}:degree:{facet.degree}:"
            f"mapped_area:{facet.mapped_projected_area}:"
            f"parent_area:{facet.parent_projected_area}:"
            f"chain:{facet.boundary_chain_id}"
            for facet in parent.boundary_facets
        )
    values.append(
        f"reference_chain_cross_parent_coverage_complete:{chain.cross_parent_coverage_complete}:"
        f"premises:{len(chain.cross_parent_premises)}"
    )
    values.extend(
        f"reference_chain_cross_parent:{premise.source_dimension}:"
        f"target_dimension:{premise.target_entity_dimension}:"
        f"source_vertices:{premise.source_vertex_ids}:"
        f"parents:{premise.incident_parent_cell_ids}:"
        f"target_entities:{premise.target_entity_ids_by_parent}:"
        f"root_traces:{premise.root_trace_ids_by_parent}:"
        f"physical_trace:{premise.physical_trace_id}:"
        f"orientations:{premise.orientation_signs}:premise:{premise.premise_id}"
        for premise in chain.cross_parent_premises
    )
    return tuple(values)


def _periodic_scalar_record(value: ExactScalar, /) -> tuple[tuple[int, int, int], ...]:
    terms = value.terms if isinstance(value, RadicalElement) else ((1, value),)
    return tuple(
        (root, coefficient.numerator, coefficient.denominator)
        for root, coefficient in terms
        if coefficient
    )


def _periodic_quotient_face_key(
    quotient_offsets: np.ndarray,
    key_offsets: np.ndarray,
    key_values: np.ndarray,
    quotient_face: int,
    orders: np.ndarray,
    /,
) -> tuple[tuple[int, tuple[int, ...]], ...] | None:
    # The caller reads the topology's host key tables once per proof.
    row = int(quotient_offsets[2]) + quotient_face
    if row < 0 or row + 1 >= len(key_offsets):
        return None
    start, stop = int(key_offsets[row]), int(key_offsets[row + 1])
    width = orders.size + 1
    if width < 2 or (stop - start) % width:
        return None
    entries = tuple(
        (
            int(key_values[offset]),
            tuple(int(value) for value in key_values[offset + 1 : offset + width]),
        )
        for offset in range(start, stop, width)
    )
    return (
        entries if len(entries) in (3, 4) and len(set(entries)) == len(entries) else None
    )


def _periodic_face_arguments(
    cell: EmbeddingCell, local_vertices: tuple[int, ...], /
) -> tuple[Expression, ...] | None:
    if (
        len(cell.coordinates) != 3
        or len(cell.reference_vertices) != len(cell.vertex_indices)
        or len(local_vertices) not in (3, 4)
    ):
        return None
    references = tuple(cell.reference_vertices[index] for index in local_vertices)
    from .._restricted_embedding import _affine_arguments

    if len(references) == 3:
        return _affine_arguments(references)
    tensor = (references[0], references[1], references[3], references[2])
    if any(
        tensor[3][axis] != tensor[1][axis] + tensor[2][axis] - tensor[0][axis]
        for axis in range(3)
    ):
        return None
    return _affine_arguments(tensor[:3])


def _periodic_face_trace(
    cell: EmbeddingCell, local_vertices: tuple[int, ...], /
) -> tuple[Expression, ...] | None:
    arguments = _periodic_face_arguments(cell, local_vertices)
    if arguments is None:
        return None
    try:
        return tuple(
            compose_expression(expression, arguments) for expression in cell.coordinates
        )
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _periodic_transform_face_trace(
    trace: tuple[Expression, ...],
    matrix: tuple[tuple[Fraction, ...], ...],
    /,
) -> tuple[Expression, ...]:
    linear = linear_combinations(
        trace,
        tuple(
            tuple(matrix[axis][coordinate] for coordinate in range(3))
            for axis in range(3)
        ),
    )
    return tuple(
        add(component, constant(matrix[axis][3], 2))
        for axis, component in enumerate(linear)
    )


def _periodic_affine_face_traces_equal(
    first: EmbeddingCell,
    first_vertices: tuple[int, ...],
    second: EmbeddingCell,
    second_vertices: tuple[int, ...],
    matrix: tuple[tuple[Fraction, ...], ...],
    /,
) -> bool:
    """Whether two affine facet traces agree after the lattice action.

    Both facets list their vertices in one canonical order, so their traces are
    affine over the same frame: the first vertex and the two axis corners that
    `_periodic_face_arguments` uses. Affine maps that agree at those three
    corners agree on the facet, and conversely.
    """
    if (
        first.affine_offset is None
        or first.affine_matrix is None
        or second.affine_offset is None
        or second.affine_matrix is None
        or len(first_vertices) != len(second_vertices)
    ):
        raise ValueError("Affine facet traces require two exact affine frames.")
    for corner in (0, 1, 2) if len(first_vertices) == 3 else (0, 1, 3):
        first_reference = first.reference_vertices[first_vertices[corner]]
        second_reference = second.reference_vertices[second_vertices[corner]]
        first_point = tuple(
            sum(
                (
                    coefficient * coordinate
                    for coefficient, coordinate in zip(row, first_reference, strict=True)
                ),
                offset,
            )
            for offset, row in zip(first.affine_offset, first.affine_matrix, strict=True)
        )
        for axis, (offset, row) in enumerate(
            zip(second.affine_offset, second.affine_matrix, strict=True)
        ):
            expected = sum(
                (
                    coefficient * coordinate
                    for coefficient, coordinate in zip(row, second_reference, strict=True)
                ),
                offset,
            )
            image = sum(
                (matrix[axis][column] * first_point[column] for column in range(3)),
                matrix[axis][3],
            )
            if image != expected:
                return False
    return True


def _periodic_facet_trace_certificate_id(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    cells: tuple[EmbeddingCell, ...],
    topology: PeriodicMeshTopology,
    /,
) -> str | None:
    """Reprove exact lifted vertex and whole mapped facet equivariance.

    ``cells`` may come from any holder: they are first reproved to be the
    current charts of ``mesh`` and ``geometry``.
    """
    try:
        geometry_id = cell_geometry_id(geometry)
    except (ArithmeticError, IndexError, KeyError, TypeError, ValueError):
        return None
    if len(cells) != sum(block.cell_count for block in mesh.blocks) or any(
        cell.owning_mesh_id != mesh.mesh_id or cell.owning_geometry_id != geometry_id
        for cell in cells
    ):
        return None
    # The provenance IDs bind the source and layout, but do not establish
    # that the supplied chart objects still contain those actual map values.
    # Reconstruct the complete current charts before using any of their
    # vertices or facet restrictions as periodic evidence.
    try:
        if any(
            current != supplied
            for current, supplied in zip(
                _iter_embedding_cells(mesh, geometry), cells, strict=True
            )
        ):
            return None
    except (ArithmeticError, IndexError, KeyError, TypeError, ValueError):
        return None
    return _current_periodic_facet_trace_id(mesh, geometry, cells, topology)


def _current_periodic_facet_trace_id(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    cells: tuple[EmbeddingCell, ...],
    topology: PeriodicMeshTopology,
    /,
) -> str | None:
    """Prove exact lifted vertex and whole mapped facet equivariance.

    ``cells`` must be the charts its caller prepared from ``mesh`` and
    ``geometry`` for this proof; charts of any other provenance go through
    `_periodic_facet_trace_certificate_id`.
    """
    if (
        mesh.topological_dimension != 3
        or mesh.ambient_dimension != 3
        or mesh.periodic_topology is None
        or topology.periodic_topology_id != mesh.periodic_topology.periodic_topology_id
        or len(cells) != sum(block.cell_count for block in mesh.blocks)
        or any(len(cell.coordinates) != 3 for cell in cells)
    ):
        return None
    try:
        rebuilt = CellMesh.from_stored_fields(
            mesh,
            actual_geometry=(
                geometry
                if topology.coordinate_source_map_id is not None
                or topology._actual_geometry is not None
                else None
            ),
        )
    except (ArithmeticError, IndexError, KeyError, TypeError, ValueError):
        return None
    if (
        rebuilt.periodic_topology is None
        or rebuilt.periodic_topology.periodic_topology_id != topology.periodic_topology_id
    ):
        return None
    representatives = np.asarray(topology.vertex_representatives, dtype=np.int64)
    shifts = np.asarray(topology.vertex_shifts, dtype=np.int64)
    fixed = np.asarray(topology.vertex_fixed_generators, dtype=np.bool_)
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    vertex_count = len(vertex_ids)
    if (
        representatives.shape != (vertex_count,)
        or shifts.shape != (vertex_count, topology.cell.rank)
        or fixed.shape != shifts.shape
        or np.any(representatives < 0)
        or np.any(representatives >= vertex_count)
        or np.any(representatives[representatives] != representatives)
        or np.any(fixed)
    ):
        return None
    points: dict[int, tuple[ExactScalar, ExactScalar, ExactScalar]] = {}
    for cell in cells:
        if len(cell.corner_images) != len(cell.vertex_indices):
            return None
        for index, image in zip(cell.vertex_indices, cell.corner_images, strict=True):
            if len(image) != 3:
                return None
            point = (image[0], image[1], image[2])
            previous = points.get(index)
            if previous is not None and previous != point:
                return None
            points[index] = point
    if len(points) != vertex_count:
        return None

    from ...discretization._periodic_exact import (
        exact_periodic_element,
        identification_orders,
        PeriodicIsometryGroup,
        reduce_periodic_exponents,
    )
    from ...discretization._periodic_topology import _entity_vertex_rows
    from .._periodic_embedding import _quotient_faces_pair_oriented

    boundary_kind = _quotient_faces_pair_oriented(mesh, topology)
    if boundary_kind is None:
        return None
    orders = identification_orders(topology.cell)
    linear_orders = np.asarray(
        topology.cell.linear_orders
        if isinstance(topology.cell, PeriodicIsometryGroup)
        else (1,) * topology.cell.rank,
        dtype=np.int64,
    )
    vertex_records = []
    for index, point in sorted(points.items()):
        root = int(representatives[index])
        root_point = points.get(root)
        if root_point is None:
            return None
        try:
            matrix = exact_periodic_element(topology.cell, shifts[index])
        except (ArithmeticError, IndexError, TypeError, ValueError):
            return None
        expected = tuple(
            sum(
                (
                    matrix[axis][coordinate] * root_point[coordinate]
                    for coordinate in range(3)
                ),
                matrix[axis][3],
            )
            for axis in range(3)
        )
        if point != expected:
            return None
        vertex_records.append(
            (
                int(vertex_ids[index]),
                int(vertex_ids[root]),
                tuple(int(value) for value in shifts[index]),
                tuple(_periodic_scalar_record(value) for value in point),
            )
        )

    face_rows = _entity_vertex_rows(mesh)[2]
    lifted_offsets = np.asarray(topology.lifted_offsets, dtype=np.int64)
    quotient_offsets = np.asarray(topology.quotient_offsets, dtype=np.int64)
    lifted_begin, lifted_end = int(lifted_offsets[2]), int(lifted_offsets[3])
    quotient_begin, quotient_end = (
        int(quotient_offsets[2]),
        int(quotient_offsets[3]),
    )
    face_count = len(face_rows)
    quotient_face_count = quotient_end - quotient_begin
    orbit_indices = (
        np.asarray(topology.orbit_indices, dtype=np.int64)[lifted_begin:lifted_end]
        - quotient_begin
    )
    face_actions = np.asarray(topology.orbit_shifts, dtype=np.int64)[
        lifted_begin:lifted_end
    ]
    if (
        lifted_end - lifted_begin != face_count
        or orbit_indices.shape != (face_count,)
        or face_actions.shape != (face_count, topology.cell.rank)
        or np.any((orbit_indices < 0) | (orbit_indices >= quotient_face_count))
    ):
        return None
    incidence = mesh.topology.incidences[-1]
    relation = incidence.relation
    valid = np.asarray(relation.valid, dtype=np.bool_)
    source_faces = np.asarray(relation.source_indices, dtype=np.int64)[valid]
    target_cells = np.asarray(relation.target_indices, dtype=np.int64)[valid]
    cell_ids = np.asarray(mesh.entity_set(3).entity_ids, dtype=np.int64)
    if (
        source_faces.shape != target_cells.shape
        or np.any((source_faces < 0) | (source_faces >= face_count))
        or np.any((target_cells < 0) | (target_cells >= cell_ids.size))
    ):
        return None
    incident_cells: dict[int, list[int]] = {row: [] for row in range(face_count)}
    for face_row, cell_row in zip(source_faces, target_cells, strict=True):
        incident_cells[int(face_row)].append(int(cell_row))
    if any(
        not incident_cells[row] or len(incident_cells[row]) > 2
        for row in range(face_count)
    ):
        return None
    cells_by_id = {cell.global_id: cell for cell in cells}
    if len(cells_by_id) != len(cells) or set(cells_by_id) != set(cell_ids.tolist()):
        return None
    quotient_rows: list[list[int]] = [[] for _ in range(quotient_face_count)]
    for face_row, orbit in enumerate(orbit_indices):
        quotient_rows[int(orbit)].append(face_row)
    face_trace_records = []
    key_offsets = np.asarray(topology.entity_key_offsets, dtype=np.int64)
    key_values = np.asarray(topology.entity_key_values, dtype=np.int64)
    for quotient_face, lifted_face_rows in enumerate(quotient_rows):
        face_key = _periodic_quotient_face_key(
            quotient_offsets, key_offsets, key_values, quotient_face, orders
        )
        if face_key is None:
            return None
        occurrences: list[
            tuple[
                EmbeddingCell, np.ndarray, tuple[int, ...], tuple[Expression, ...] | None
            ]
        ] = []
        for face_row in lifted_face_rows:
            face_vertices = tuple(int(value) for value in face_rows[face_row])
            if len(face_vertices) not in (3, 4):
                return None
            face_vertex_ids = {int(vertex_ids[vertex]) for vertex in face_vertices}
            for cell_row in incident_cells[face_row]:
                cell_id = int(cell_ids[cell_row])
                cell = cells_by_id[cell_id]
                if not any(
                    {cell.vertex_ids[local_vertex] for local_vertex in route}
                    == face_vertex_ids
                    for route in cell.facet_routes
                ):
                    return None
                local_by_key: dict[tuple[int, tuple[int, ...]], int] = {}
                for vertex in face_vertices:
                    root = int(representatives[vertex])
                    relative = reduce_periodic_exponents(
                        shifts[vertex] - face_actions[face_row], orders
                    )
                    relative = np.asarray(relative, dtype=np.int64)
                    relative[fixed[vertex]] = 0
                    key = (
                        int(vertex_ids[root]),
                        tuple(int(value) for value in relative),
                    )
                    if key in local_by_key:
                        return None
                    try:
                        local_by_key[key] = cell.vertex_indices.index(vertex)
                    except ValueError:
                        return None
                face_action = np.asarray(face_actions[face_row], dtype=np.int64)
                if set(local_by_key) != set(face_key):
                    alignment_offset = None
                    for local_root, local_winding in local_by_key:
                        for canonical_root, canonical_winding in face_key:
                            if local_root != canonical_root:
                                continue
                            candidate = reduce_periodic_exponents(
                                np.asarray(local_winding, dtype=np.int64)
                                - np.asarray(canonical_winding, dtype=np.int64),
                                orders,
                            )
                            if any(
                                (int(order) > 0 and int(candidate[axis]) != 0)
                                or (
                                    int(order) == 0
                                    and (
                                        int(linear_orders[axis]) <= 0
                                        or int(candidate[axis]) % int(linear_orders[axis])
                                        != 0
                                    )
                                )
                                for axis, order in enumerate(orders)
                            ):
                                continue
                            aligned: dict[tuple[int, tuple[int, ...]], int] = {}
                            for (root, winding), local_vertex in local_by_key.items():
                                normalized = reduce_periodic_exponents(
                                    np.asarray(winding, dtype=np.int64)
                                    - np.asarray(candidate, dtype=np.int64),
                                    orders,
                                )
                                aligned_key = (
                                    root,
                                    tuple(int(value) for value in normalized),
                                )
                                if aligned_key in aligned:
                                    break
                                aligned[aligned_key] = local_vertex
                            if set(aligned) == set(face_key):
                                alignment_offset = candidate
                                local_by_key = aligned
                                break
                        if alignment_offset is not None:
                            break
                    if alignment_offset is None:
                        return None
                    face_action = np.asarray(
                        reduce_periodic_exponents(
                            face_action + np.asarray(alignment_offset, dtype=np.int64),
                            orders,
                        ),
                        dtype=np.int64,
                    )
                local_vertices = tuple(local_by_key[key] for key in face_key)
                trace: tuple[Expression, ...] | None = None
                if cell.affine:
                    # An affine facet trace is fixed by its frame corner
                    # images; only the facet frame itself is owed here.
                    if _periodic_face_arguments(cell, local_vertices) is None:
                        return None
                else:
                    trace = _periodic_face_trace(cell, local_vertices)
                    if trace is None:
                        return None
                occurrences.append((cell, face_action, local_vertices, trace))
        if len(occurrences) == 1:
            face_trace_records.append((quotient_face, face_key, "physical-boundary"))
            continue
        if len(occurrences) != 2:
            return None
        first_cell, first_action, first_local, first_trace = occurrences[0]
        second_cell, second_action, second_local, second_trace = occurrences[1]
        action_delta = reduce_periodic_exponents(second_action - first_action, orders)
        try:
            action = exact_periodic_element(topology.cell, action_delta)
            if first_trace is None and second_trace is None:
                traces_equal = _periodic_affine_face_traces_equal(
                    first_cell, first_local, second_cell, second_local, action
                )
            else:
                if first_trace is None:
                    first_trace = _periodic_face_trace(first_cell, first_local)
                if second_trace is None:
                    second_trace = _periodic_face_trace(second_cell, second_local)
                if first_trace is None or second_trace is None:
                    return None
                traces_equal = all(
                    expression_equal(first, second)
                    for first, second in zip(
                        _periodic_transform_face_trace(first_trace, action),
                        second_trace,
                        strict=True,
                    )
                )
        except (ArithmeticError, IndexError, TypeError, ValueError, ZeroDivisionError):
            return None
        if not traces_equal:
            return None
        face_trace_records.append(
            (
                quotient_face,
                face_key,
                first_cell.global_id,
                second_cell.global_id,
                tuple(int(value) for value in action_delta),
            )
        )
    return canonical_fingerprint(
        {
            "kind": "periodic-current-oriented-facet-traces",
            "mesh": mesh.mesh_id,
            "geometry": cell_geometry_id(geometry),
            "periodic_topology": topology.periodic_topology_id,
            "quotient": array_tree_fingerprint(topology.quotient),
            "boundary_kind": boundary_kind,
            "vertices": tuple(vertex_records),
            "facets": tuple(face_trace_records),
        }
    )


def _proof(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    validity: CellValidityCertificate,
    binding: MeshCertificateBinding,
    cells: tuple[EmbeddingCell, ...] | None,
    map_error: Exception | None,
    /,
    *,
    periodic: PeriodicMeshTopology | None,
    periodic_restriction: PeriodicRestrictionPremise | None,
) -> _ProofOutcome:
    cell_ids = cell_global_ids(mesh)
    statuses = np.asarray(validity.status, dtype=np.int32)
    if statuses.shape != cell_ids.shape:
        raise ValueError(
            "Validity certificate rows do not align with current mesh cells."
        )
    checks = ["cell_validity"]
    state_findings: list[MeshCertificateFinding] = []
    periodic_affine_degree: PeriodicAffineTorusDegreeEvidence | None = None
    periodic_restriction_evidence: PeriodicRestrictionPartitionEvidence | None = None
    periodic_mapped_degree: PeriodicMappedTorusDegreeEvidence | None = None
    for index, status in enumerate(statuses.tolist()):
        if status == CellValidityStatus.INVALID:
            state_findings.append(
                MeshCertificateFinding(
                    "cell_validity",
                    "violated",
                    "cell",
                    (int(cell_ids[index]),),
                    detail="The input-bound local coordinate-map validity proof found a nonpositive or degenerate cell.",
                )
            )
        elif status == CellValidityStatus.UNRESOLVED:
            state_findings.append(
                MeshCertificateFinding(
                    "cell_validity",
                    "unresolved",
                    "cell",
                    (int(cell_ids[index]),),
                    detail="The input-bound local coordinate-map validity proof did not decide this cell.",
                )
            )
    if not validity.all_certified:
        counts = EmbeddingCounts(cell_count=len(cell_ids))
        return _ProofOutcome(tuple(state_findings), tuple(checks), counts, ())
    if map_error is not None or cells is None:
        error = map_error or UnsupportedEmbeddingMap(
            "Exact embedding cells were not prepared."
        )
        state_findings.append(
            MeshCertificateFinding(
                "exact_embedding_map",
                "unresolved",
                "mesh",
                detail=str(error),
            )
        )
        return _ProofOutcome(
            tuple(state_findings),
            tuple((*checks, "exact_embedding_map")),
            EmbeddingCounts(cell_count=len(cell_ids)),
            (),
        )
    checks.append("exact_embedding_map")
    state_findings.extend(_shared_vertex_findings(cells))
    checks.append("shared_vertex_trace")
    boundary_facet_count = 0
    shell_count = 0
    boundary_values: list[str] = []
    degree_one_boundary: str | None = None
    global_degree_route: str | None = None
    periodic_shell_degree_topology: str | None = None
    reference_chain_attempt = (
        _reference_chain_replay(mesh, geometry) if periodic is None else None
    )
    reference_chain_certificate = (
        reference_chain_attempt[0] if reference_chain_attempt is not None else None
    )
    parent_embedding = (
        reference_chain_attempt[1] if reference_chain_attempt is not None else None
    )
    reference_chain_ready = (
        reference_chain_certificate is not None
        and parent_embedding is not None
        and reference_chain_certificate.status == "certified"
        and not reference_chain_certificate.findings
        and reference_chain_certificate.cross_parent_coverage_complete
        and parent_embedding.status == "certified"
        and reference_chain_certificate.parent_embedding_id
        == parent_embedding.certificate_id
        and not state_findings
    )
    if reference_chain_attempt is not None:
        checks.append("forward_reference_chain_attempt")
    if reference_chain_ready:
        map_findings: list[MeshCertificateFinding] = []
        map_witnesses: list[MeshEmbeddingWitness] = []
        checks.append("forward_reference_chain_cell_injectivity")
        injective_cells: set[int] = set()
    elif periodic is not None:
        map_findings, map_witnesses, injective_cells = _cell_map_findings(
            cells, binding=binding
        )
        state_findings.extend(map_findings)
    else:
        # The nonperiodic route decides with its boundary which cells owe a proof.
        map_findings, map_witnesses, injective_cells = [], [], set()
    checks.append("cell_map_injectivity")
    reference_chain_used = reference_chain_ready and not state_findings
    if periodic is not None:
        from .._periodic_affine_degree import certify_affine_torus_degree

        degree_result = certify_affine_torus_degree(
            mesh, geometry, validity, cells, binding.binding_id
        )
        if degree_result.applicable:
            checks.extend(degree_result.checks)
            state_findings.extend(degree_result.findings)
            periodic_affine_degree = degree_result.evidence
            checks.append("periodic_exact_cell_contacts")
            if degree_result.evidence is not None:
                checks.append("periodic_closed_quotient")
                boundary_values.append(
                    f"periodic_affine_torus_degree_one:{degree_result.evidence.evidence_id}"
                )
            if any(
                finding.check == "periodic_affine_torus_degree_one"
                and finding.status == "violated"
                for finding in degree_result.findings
            ):
                state_findings.append(
                    MeshCertificateFinding(
                        "periodic_cell_contact",
                        "violated",
                        "mesh",
                        detail=(
                            "A positive connected torus map with degree greater than one "
                            "cannot be injective on the quotient."
                        ),
                    )
                )
        else:
            mapped_result = None
            periodic_cells, periodic_topology = cells, periodic
            facet_trace: list[str | None] = []

            def facet_trace_id() -> str | None:
                # The certificate prepared these charts from this mesh and
                # geometry for this proof, and all four are fixed within it, so
                # one current-chart trace proof serves every route.
                if not facet_trace:
                    facet_trace.append(
                        _current_periodic_facet_trace_id(
                            mesh, geometry, periodic_cells, periodic_topology
                        )
                    )
                return facet_trace[0]

            if any(not cell.affine for cell in cells) and not state_findings:
                trace_id = facet_trace_id()
                if trace_id is not None:
                    from .._periodic_embedding import (
                        certify_periodic_mapped_torus_degree,
                    )

                    local_injectivity_id = canonical_fingerprint(
                        {
                            "kind": "periodic-mapped-local-injectivity",
                            "binding": binding.binding_id,
                            "validity": validity.certificate_id,
                            "witnesses": tuple(
                                witness.witness_id for witness in map_witnesses
                            ),
                            "reference_chain": (
                                None
                                if reference_chain_certificate is None
                                else reference_chain_certificate.certificate_id
                            ),
                        }
                    )
                    mapped_result = certify_periodic_mapped_torus_degree(
                        mesh,
                        geometry,
                        validity,
                        cells,
                        periodic,
                        binding.binding_id,
                        local_injectivity_id,
                        trace_id,
                    )
            if mapped_result is not None and mapped_result.applicable:
                checks.extend(mapped_result.checks)
                state_findings.extend(mapped_result.findings)
                periodic_mapped_degree = mapped_result.evidence
                checks.append("periodic_exact_cell_contacts")
                if mapped_result.evidence is not None:
                    checks.append("periodic_closed_quotient")
                    boundary_values.append(
                        "periodic_mapped_torus_degree_one:"
                        f"{mapped_result.evidence.evidence_id}"
                    )
                if any(
                    finding.check == "periodic_mapped_torus_degree_one"
                    and finding.status == "violated"
                    for finding in mapped_result.findings
                ):
                    state_findings.append(
                        MeshCertificateFinding(
                            "periodic_cell_contact",
                            "violated",
                            "mesh",
                            detail=(
                                "A positive local homeomorphism with degree greater "
                                "than one cannot be injective on the quotient."
                            ),
                        )
                    )
            else:
                restriction_state = EmbeddingState(tuple(state_findings), tuple(checks))
                restriction_evidence = None
                if periodic_restriction is not None and not state_findings:
                    restriction_trace_id = facet_trace_id()
                    if restriction_trace_id is not None:
                        restriction_evidence = certify_periodic_restriction_partition(
                            restriction_state,
                            mesh,
                            geometry,
                            validity,
                            periodic_restriction,
                            restriction_trace_id,
                        )
                if restriction_evidence is not None:
                    periodic_restriction_evidence = restriction_evidence
                    checks.extend(
                        check for check in restriction_state.checks if check not in checks
                    )
                    checks.extend(
                        check
                        for check in (
                            "periodic_exact_cell_contacts",
                            "periodic_closed_quotient",
                        )
                        if check not in checks
                    )
                    boundary_values.append(
                        "periodic_restriction_partition:"
                        f"{restriction_evidence.evidence_id}"
                    )
                else:
                    contact_findings, quotient_boundary, exterior_only = (
                        _periodic_contacts(
                            mesh, cells, periodic, facet_trace_id, not state_findings
                        )
                    )
                    state_findings.extend(contact_findings)
                    checks.append("periodic_exact_cell_contacts")
                    if quotient_boundary == "closed":
                        checks.append("periodic_closed_quotient")
                    elif quotient_boundary == "with_boundary":
                        checks.append("periodic_subdomain_boundary")
                    if exterior_only:
                        checks.append("periodic_exterior_cell_contacts")
                        if not contact_findings:
                            periodic_shell_degree_topology = periodic.periodic_topology_id
                            checks.append("periodic_global_degree_one_injectivity")
                            boundary_values.extend(
                                (
                                    "periodic_global_degree_one:positive-local-jacobians-and-canceled-quotient-traces",
                                    "periodic_global_degree_argument:embedded-connected-shell-in-noncompact-cover-has-degree-one-inside",
                                    "injectivity_argument:positive-local-degree-makes-each-regular-preimage-contribute-one",
                                )
                            )
    elif reference_chain_used:
        if reference_chain_certificate is None or parent_embedding is None:
            raise RuntimeError(
                "Reference-chain embedding proof requires its certified premise."
            )
        boundary_facet_count, shell_count = _boundary_inventory(cells)
        boundary_values.extend(_reference_chain_exact_values(reference_chain_certificate))
        checks.extend(("parent_global_embedding", "forward_reference_chain_embedding"))
    else:
        (
            boundary,
            boundary_facet_count,
            shell_count,
            boundary_values,
            degree_one_boundary,
            exterior_cells,
        ) = _boundary_findings(
            mesh,
            cells,
            prove_radial=all(
                isinstance(element, FiniteElementSpec)
                and element.family == _EQUISPACED_CUBIC
                for element in geometry.elements
            ),
        )
        # Positive local Jacobians, exactly canceling interior traces and one
        # embedded closed shell make the map injective: it has degree zero
        # outside the shell, the degree changes by one across it, and each
        # regular preimage contributes one. No interior cell pair is then owed,
        # and only the cells that own exterior facets owe an injectivity proof
        # (their facets must be embedded patches); every other cell enters
        # through its certified positive Jacobian.
        owing: NDArray[np.bool_] | None = None
        if not state_findings and not boundary:
            if degree_one_boundary is not None:
                owing = np.zeros((len(cells),), dtype=np.bool_)
            elif exterior_cells is not None:
                owing = np.zeros((len(cells),), dtype=np.bool_)
                owing[np.asarray(exterior_cells, dtype=np.intp)] = True
        map_findings, map_witnesses, injective_cells = _cell_map_findings(
            cells, binding=binding, owing=owing
        )
        state_findings.extend(map_findings)
        state_findings.extend(boundary)
        checks.extend(("oriented_boundary", "exterior_degree"))
        local_premises = not state_findings
        contact_values: list[str] = []
        participants: NDArray[np.bool_] | None = None
        if local_premises and degree_one_boundary is not None:
            degree_route = degree_one_boundary
            participants = np.zeros((len(cells),), dtype=np.bool_)
        elif local_premises and exterior_cells is not None:
            # A shell whose facets are not all planar is embedded when the
            # injective cells that own its facets meet only in their declared
            # strata: two exterior facets then meet only in their own.
            degree_route = "embedded_exterior_boundary_by_exterior_cell_contacts"
            participants = np.zeros((len(cells),), dtype=np.bool_)
            participants[np.asarray(exterior_cells, dtype=np.intp)] = True
        else:
            degree_route = None
        if (
            participants is not None
            and not np.any(participants)
            and not any(cell.kind == "polyhedron" for cell in cells)
        ):
            # Only a vertex-defined polyhedron owes a local premise here.
            contact_findings: list[MeshCertificateFinding] = []
        else:
            contact_findings = _nonperiodic_contacts(
                mesh,
                geometry,
                cells,
                contact_values,
                injective_cells=injective_cells,
                participants=participants,
            )
        boundary_values.extend(contact_values)
        if degree_route is None:
            checks.append("exact_cell_contacts")
        elif participants is not None and np.any(participants):
            checks.append("exterior_cell_contacts")
        state_findings.extend(contact_findings)
        if degree_route is not None and not contact_findings:
            global_degree_route = degree_route
            boundary_values.extend(
                (
                    "global_degree_one:positive-local-jacobians-and-canceled-interior-traces",
                    "global_degree_argument:embedded-oriented-closed-shell-has-winding-one-inside",
                    "injectivity_argument:positive-local-degree-makes-each-regular-preimage-contribute-one",
                )
            )
            checks.append("global_degree_one_injectivity")
    witnesses: list[MeshEmbeddingWitness] = []
    if validity.all_certified:
        witnesses.append(
            MeshEmbeddingWitness(
                "positive_local_validity",
                (binding.binding_id, validity.certificate_id),
                tuple(int(value) for value in cell_ids),
            )
        )
    witnesses.extend(map_witnesses)
    if reference_chain_used:
        if reference_chain_certificate is None or parent_embedding is None:
            raise RuntimeError(
                "Reference-chain embedding witness requires its certified premise."
            )
        witnesses.append(
            MeshEmbeddingWitness(
                "forward_reference_chain_injectivity",
                (
                    binding.binding_id,
                    validity.certificate_id,
                    parent_embedding.certificate_id,
                    reference_chain_certificate.certificate_id,
                ),
                tuple(int(value) for value in cell_ids),
                tuple(boundary_values),
            )
        )
    if global_degree_route is not None:
        witnesses.append(
            MeshEmbeddingWitness(
                "global_degree_one_injectivity",
                (
                    binding.binding_id,
                    validity.certificate_id,
                    global_degree_route,
                    "exact_internal_trace_cancellation",
                    "single_shell_oriented_degree_one",
                ),
                tuple(int(value) for value in cell_ids),
                tuple(boundary_values),
            )
        )
    if periodic_shell_degree_topology is not None:
        witnesses.append(
            MeshEmbeddingWitness(
                "periodic_global_degree_one_injectivity",
                (
                    binding.binding_id,
                    validity.certificate_id,
                    periodic_shell_degree_topology,
                    "embedded_quotient_boundary_by_exterior_cell_contacts",
                    "exact_quotient_trace_cancellation",
                    "single_shell_noncompact_cover_degree_one",
                ),
                tuple(int(value) for value in cell_ids),
                tuple(boundary_values),
            )
        )
    if not any(value.status in ("violated", "unresolved") for value in state_findings):
        premises = [binding.binding_id, validity.certificate_id]
        if periodic is not None:
            premises.append(periodic.periodic_topology_id)
        witnesses.append(
            MeshEmbeddingWitness(
                "complete_global_cell_contact_theorem",
                tuple(premises),
                tuple(int(value) for value in cell_ids),
                tuple(boundary_values),
            )
        )
    counts = EmbeddingCounts(
        cell_count=len(cell_ids),
        source_bound_count=len(cells),
        boundary_facet_count=boundary_facet_count,
        shell_count=shell_count,
    )
    return _ProofOutcome(
        tuple(state_findings),
        tuple(dict.fromkeys(checks)),
        counts,
        tuple(witnesses),
        periodic_affine_degree,
        periodic_restriction_evidence,
        periodic_mapped_degree,
    )


def _topological_boundary_inventory(mesh: CellMesh, /) -> tuple[int, int]:
    """Boundary faces and their edge-connected shells of a tetrahedral mesh."""
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    face_counts: dict[tuple[int, ...], int] = defaultdict(int)
    for block in mesh.blocks:
        routes = reference_cell_topology(block.cell_kind).entities[2]
        for row in vertex_ids[np.asarray(block.vertices, dtype=np.int64)].tolist():
            for route in routes:
                face_counts[tuple(sorted(row[int(index)] for index in route))] += 1
    boundary = [face for face, count in face_counts.items() if count == 1]
    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, face in enumerate(boundary):
        for left, right in combinations(face, 2):
            edge_faces[(left, right)].append(index)
    parent = list(range(len(boundary)))

    def root(index: int, /) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for incident in edge_faces.values():
        for other in incident[1:]:
            parent[root(other)] = root(incident[0])
    return len(boundary), len({root(index) for index in range(len(boundary))})


def _nested_restriction_outcome(
    mesh: CellMesh,
    validity: CellValidityCertificate,
    binding: MeshCertificateBinding,
    premise: NestedRestrictionPremise,
    evidence: NestedRestrictionEmbeddingEvidence,
    /,
) -> _ProofOutcome:
    """Global embedding of a nested restriction from its certified source."""
    cell_ids = tuple(int(value) for value in cell_global_ids(mesh).tolist())
    boundary_facet_count, shell_count = (
        _topological_boundary_inventory(mesh)
        if mesh.topological_dimension == 3 and mesh.ambient_dimension == 3
        else (0, 0)
    )
    values = (
        f"route:{evidence.route}",
        f"parent_embedding:{evidence.source_embedding_certificate_id}",
        f"parent:{evidence.source_mesh_id}:{evidence.source_geometry_id}",
        f"transition:{evidence.transition_id}",
        f"nested_restriction_evidence:{evidence.evidence_id}",
        f"parents:{evidence.parent_count}:children:{evidence.child_count}",
    )
    premises = (binding.binding_id, validity.certificate_id)
    witnesses = (
        MeshEmbeddingWitness("positive_local_validity", premises, cell_ids),
        MeshEmbeddingWitness(
            "nested_restriction_embedding",
            (
                *premises,
                premise.source_embedding.certificate_id,
                premise.transition.transition_id,
                evidence.evidence_id,
            ),
            cell_ids,
            values,
        ),
        MeshEmbeddingWitness(
            "complete_global_cell_contact_theorem", premises, cell_ids, values
        ),
    )
    return _ProofOutcome(
        (),
        (
            "cell_validity",
            "nested_restriction_source_embedding",
            "nested_restriction_exact_transition",
            "nested_restriction_parent_tiling",
            "nested_restriction_conforming_subdivision",
        ),
        EmbeddingCounts(
            cell_count=len(cell_ids),
            source_bound_count=len(cell_ids),
            boundary_facet_count=boundary_facet_count,
            shell_count=shell_count,
        ),
        witnesses,
    )


def certify_global_embedding(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    validity: CellValidityCertificate,
    /,
    *,
    junction_vertices: ArrayLike | None = None,
    periodic: PeriodicMeshTopology | None = None,
    periodic_restriction: PeriodicRestrictionPremise | None = None,
    nested_restriction: NestedRestrictionPremise | None = None,
    validated_validity: ComputedCellValidity | ValidatedCellValidityParent | None = None,
    tetrahedral_degree: bool = False,
) -> GlobalEmbeddingCertificate:
    """Certify exact global cell contacts after local coordinate-map validation.

    ``nested_restriction`` carries a certified source embedding and the exact
    transition to this target; ``tetrahedral_degree`` offers the native degree
    theorem of affine tetrahedra; see :class:`GlobalEmbeddingCertificate`.
    """
    return GlobalEmbeddingCertificate(
        mesh,
        geometry,
        validity,
        junction_vertices=junction_vertices,
        periodic=periodic,
        periodic_restriction=periodic_restriction,
        nested_restriction=nested_restriction,
        validated_validity=validated_validity,
        tetrahedral_degree=tetrahedral_degree,
    )


@final
class ValidatedGlobalEmbedding:
    """Host-only embedding proof computed for these exact object operands."""

    __slots__ = ("mesh", "geometry", "validity", "certificate")

    def __init__(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        validity: CellValidityCertificate,
        /,
        *,
        validated_validity: ComputedCellValidity
        | ValidatedCellValidityParent
        | None = None,
    ) -> None:
        self.mesh = mesh
        self.geometry = geometry
        self.validity = validity
        self.certificate = certify_global_embedding(
            mesh, geometry, validity, validated_validity=validated_validity
        )

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("A validated embedding artifact is immutable.")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("A validated embedding artifact is immutable.")

    def __reduce_ex__(self, protocol: SupportsIndex, /) -> NoReturn:
        raise TypeError("Validated global embedding cannot be serialized.")

    def require(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        validity: CellValidityCertificate,
        /,
    ) -> GlobalEmbeddingCertificate:
        if (
            self.mesh is not mesh
            or self.geometry is not geometry
            or self.validity is not validity
        ):
            raise ValueError(
                "Validated embedding binds different exact mesh or geometry objects."
            )
        self.certificate.require_inputs(mesh, geometry, validity)
        return self.certificate
