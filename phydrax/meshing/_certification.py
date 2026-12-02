#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Compose native mesh acceptance from actual source and coordinate operands."""

from __future__ import annotations

import json
from typing import assert_never, final, NoReturn, SupportsIndex, TYPE_CHECKING

import equinox as eqx
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization import CellGeometrySpec, CellMesh
from ..discretization._cell_geometry_validity import (
    affine_tetrahedra,
    cell_geometry_id,
    CellValidityCertificate,
    ComputedCellValidity,
    ValidatedCellValidityParent,
)
from ..discretization._surface_chart_records import SurfaceChartWitness
from ..geometry._domain_certification import (
    certify_domain_coverage,
    coverage_region_occurrence_paths,
    DomainCoverageCertificate,
)
from ..geometry._domain_coverage import PiecewiseLinearDomain
from ..geometry._embedding_state import MeshCertificateFinding
from ..geometry._global_embedding import (
    _junction_ids,
    certify_global_embedding,
    GlobalEmbeddingCertificate,
    ValidatedGlobalEmbedding,
)
from ..geometry._mesh_certificates import (
    _same_tree_content,
    certificate_status,
    MeshCertificateStatus,
)
from ..geometry._meshing_domain import MeshingDomain
from ..geometry._nested_restriction_embedding import NestedRestrictionPremise
from ..geometry._source_boundary_records import (
    SourceBoundaryChartWitness,
    SourceBoundaryDistanceWitness,
    SourceBoundaryFaceImageWitness,
    SourceBoundaryPointWitness,
    SourceBoundaryQuery,
    SurfaceEnvelopeDistanceWitness,
)
from ..geometry._source_fidelity import (
    certify_source_fidelity,
    validate_source_entity_scope,
    ValidatedSourceFidelityWitness,
)
from ..geometry._source_fidelity_certificate import (
    SourceFidelityCertificate,
    SourceFidelityWitness,
)
from ..geometry.implicit._chart_restriction import (
    ImplicitChartPremise,
    ValidatedImplicitChartParent,
)
from ..geometry.multiregion_surface import (
    MultiRegionSurfaceEvidence,
    MultiRegionSurfaceState,
    MultiRegionSurfaceTopology,
    validate_multiregion_surface,
)
from ..geometry.surface import SurfaceModel
from ._association import GeometryAssociation
from ._audit import (
    audit_cell_mesh,
    CellMeshAuditDisposition,
    CellMeshAuditPolicy,
    CellMeshAuditReport,
)
from ._certification_inputs import MeshCertificationInputs, validated_fidelity_witness
from ._contracts import MeshingFailure, MeshingFailureCategory
from ._layer_core_root_geometry import ComputedLayerCoreRoot
from ._native_cad_certificate import NativeCadCertificate
from ._native_construction import NativeMeshOrganization
from ._organization import MeshAttribute, MeshLabel, MeshPatch, MeshZone


if TYPE_CHECKING:
    from ..geometry.implicit._source_charts import _ImplicitChartHandoff


def _require_route_geometry(inputs: MeshCertificationInputs, /) -> None:
    mesh = inputs.mesh
    dimensions = (mesh.topological_dimension, mesh.ambient_dimension)
    route = inputs.schedule.route
    match route:
        case (
            "volume_plc"
            | "volume_plc_fidelity"
            | "volume_implicit"
            | "volume_layer"
            | "volume_cad"
            | "mapped_volume"
        ):
            supported = dimensions == (3, 3)
        case "surface":
            supported = dimensions == (2, 3)
        case "planar":
            supported = dimensions == (2, 2)
        case "curve":
            supported = dimensions[0] == 1 and dimensions[1] in (1, 2, 3)
        case "periodic":
            supported = (
                dimensions in ((2, 2), (3, 3)) and mesh.periodic_topology is not None
            )
        case _:
            assert_never(route)
    if not supported:
        raise ValueError(
            "The mesh dimensions and quotient topology must match its certification route."
        )


def _declared_junction_findings(
    inputs: MeshCertificationInputs, /
) -> tuple[MeshCertificateFinding, ...]:
    if inputs.junction_vertices is None or inputs.mesh.topological_dimension != 1:
        return ()
    mesh = inputs.mesh
    rows = np.concatenate(
        [np.asarray(block.vertices, dtype=np.int64).reshape(-1) for block in mesh.blocks]
    )
    valence = np.bincount(rows, minlength=mesh.coordinates.shape[0])
    identifiers = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    undeclared = identifiers[
        (valence > 2) & ~np.isin(identifiers, inputs.junction_vertices)
    ]
    if not undeclared.size:
        return ()
    return (
        MeshCertificateFinding(
            "undeclared_curve_junction",
            "violated",
            "vertex",
            tuple(int(value) for value in undeclared),
            detail="A curve junction joins more than two intervals without a source declaration.",
        ),
    )


def _multiregion_proof(
    inputs: MeshCertificationInputs, organization: NativeMeshOrganization, /
) -> MultiRegionSurfaceEvidence | None:
    topology = organization.multiregion_surface
    if topology is None:
        return None
    mesh = inputs.mesh
    domain = inputs.feature_source
    if not isinstance(domain, MeshingDomain) or mesh.topological_dimension != 2:
        raise ValueError("A multiregion surface needs its authoritative meshing domain.")
    associations = [
        value
        for value in organization.associations
        if value.source_id == domain.source_id
        and value.source_revision == domain.source_revision
        and value.target_entity_set_id == mesh.entity_set(2).entity_set_id
    ]
    if len(associations) != 1:
        raise ValueError("Multiregion faces require a unique source association.")
    association = associations[0]
    face_ids = np.concatenate(
        [np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks]
    )
    faces = np.concatenate(
        [np.asarray(block.vertices, dtype=np.int64) for block in mesh.blocks]
    )
    rows = association.target_rows(face_ids)
    if (
        not np.all(np.asarray(association.resolved)[rows])
        or np.any(np.asarray(association.ambiguous)[rows])
        or np.any(np.asarray(association.orientations)[rows] != 1)
    ):
        raise ValueError("Multiregion faces need resolved, oriented source associations.")
    try:
        patches = np.asarray(
            [
                domain.resolve_entity_id(
                    2,
                    association.source_entity_ids[row],
                    occurrence_path=association.source_occurrence_paths[row],
                )
                for row in rows
            ],
            dtype=np.int64,
        )
    except ValueError as exc:
        raise ValueError(
            "Multiregion face association does not identify a source patch."
        ) from exc
    expected = domain.multiregion_surface(
        mesh.coordinates,
        faces,
        patches,
        vertex_global_ids=mesh.vertex_global_ids,
        cell_global_ids=face_ids,
    )
    if expected is None or not _same_tree_content(expected, topology):
        raise ValueError(
            "Multiregion topology differs from source region-side incidence."
        )
    positions = np.zeros((topology.vertex_capacity, 3), dtype=np.float64)
    positions[: topology.vertex_count] = np.asarray(mesh.coordinates)
    proof = validate_multiregion_surface(
        topology, MultiRegionSurfaceState(topology, positions)
    )
    if not proof.accepted:
        raise ValueError(f"Multiregion surface validation failed: {proof.status.name}.")
    return proof


def _acceptance_audit_policy(
    inputs: MeshCertificationInputs, multiregion: MultiRegionSurfaceEvidence | None, /
) -> CellMeshAuditPolicy:
    disposition = CellMeshAuditDisposition
    declared_curve = (
        inputs.mesh.topological_dimension == 1 and inputs.junction_vertices is not None
    )
    return CellMeshAuditPolicy(
        nonmanifold=disposition.RECORD
        if declared_curve or multiregion is not None
        else disposition.REJECT,
        watertight_boundary=(
            disposition.REJECT
            if "open_boundary" in inputs.schedule.required_audit_checks
            else disposition.SKIP
        ),
    )


def _audit_findings(
    inputs: MeshCertificationInputs,
    audit: CellMeshAuditReport,
    multiregion: MultiRegionSurfaceEvidence | None,
    /,
) -> tuple[MeshCertificateFinding, ...]:
    missing = tuple(
        name
        for name in inputs.schedule.required_audit_checks
        if name not in audit.evaluated_checks
    )
    if missing:
        raise ValueError(
            f"Native acceptance requires evaluated audit checks: {missing!r}."
        )
    junctions = _declared_junction_findings(inputs)
    excused = (
        ("nonmanifold_facets", "nonmanifold_vertices")
        if inputs.mesh.topological_dimension == 1
        and inputs.junction_vertices is not None
        and not junctions
        else ()
    )
    if multiregion is not None:
        excused = ("nonmanifold_facets", "nonmanifold_edges", "nonmanifold_vertices")
    findings = list(junctions)
    required = set(inputs.schedule.required_audit_checks)
    rejected = tuple(name for name in audit.issues if name not in excused)
    counted = tuple(
        name
        for name, count in audit.check_counts
        if count and name in required and name not in excused
    )
    for name in dict.fromkeys((*rejected, *counted)):
        prefix = "association_source_witness_detail:"
        if name.startswith(prefix):
            try:
                evidence = json.loads(name[len(prefix) :])
                scopes = evidence["target_scopes"]
                if not isinstance(scopes, list) or any(
                    not isinstance(scope, list)
                    or len(scope) != 2
                    or not isinstance(scope[0], str)
                    or not isinstance(scope[1], list)
                    or any(
                        type(identifier) is not int or identifier < 0
                        for identifier in scope[1]
                    )
                    for scope in scopes
                ):
                    raise ValueError("Malformed target entity scopes.")
                identifiers = tuple(
                    sorted(
                        {
                            identifier
                            for _entity_set, values in scopes
                            for identifier in values
                        }
                    )
                )
                detail = (
                    f"{evidence['stage']}: {evidence['reason']}; "
                    f"witness={evidence['witness_id']!r}; target_scopes={scopes!r}"
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Malformed source-witness audit evidence.") from error
            findings.append(
                MeshCertificateFinding(
                    "association_source_witness",
                    "violated",
                    "mesh",
                    identifiers,
                    detail=detail,
                )
            )
        else:
            status = "unresolved" if name.startswith("unresolved_") else "violated"
            findings.append(MeshCertificateFinding(name, status, "mesh"))
    for name in audit.unresolved:
        findings.append(MeshCertificateFinding(name, "unresolved", "mesh"))
    return tuple(findings)


def _coverage_operands(
    inputs: MeshCertificationInputs,
    fidelity: SourceFidelityCertificate | None,
    /,
) -> tuple[SourceBoundaryQuery | None, SourceFidelityCertificate | None]:
    """Return the source query and fidelity proof that material coverage consumes."""
    if (
        isinstance(inputs.domain, PiecewiseLinearDomain)
        and inputs.source is not None
        and (inputs.source.source_id, inputs.source.source_revision)
        != (inputs.domain.source_id, inputs.domain.source_revision)
    ):
        # A derived affine domain carries its own content revision. Its
        # coverage is an exact chain comparison that needs no continuous
        # source query; fidelity is certified separately.
        return None, None
    return inputs.source, fidelity


def _feature_witness_scope(
    witness: SourceFidelityWitness, /
) -> tuple[int, set[tuple[str, tuple[str, ...]]]] | None:
    """Interpret actual entity correspondence, never a distance-only bound."""
    match witness:
        case SourceBoundaryChartWitness():
            dimension = witness.chart_dimension
            identifiers = witness.source_entity_ids
        case SourceBoundaryFaceImageWitness():
            dimension = 2
            identifiers = witness.source_entity_ids
        case SourceBoundaryPointWitness():
            dimension = 0
            identifiers = witness.source_entity_ids
        case SurfaceChartWitness():
            dimension = 2
            identifiers = witness.geometry_entity_ids
        case SurfaceEnvelopeDistanceWitness() | SourceBoundaryDistanceWitness():
            return None
        case _:
            assert_never(witness)
    return dimension, set(zip(identifiers, witness.occurrence_paths, strict=True))


def _feature_findings(
    inputs: MeshCertificationInputs,
    certificates: tuple[SourceFidelityCertificate, ...],
    native_cad: NativeCadCertificate | None,
    /,
) -> tuple[tuple[MeshCertificateFinding, ...], tuple[MeshCertificateFinding, ...]]:
    failures: list[MeshCertificateFinding] = []
    recorded: list[MeshCertificateFinding] = []
    cad_records = inputs.native_cad_records
    for feature in inputs.protected_features or ():
        owner = inputs.feature_source
        if owner is None:
            raise ValueError(
                "Protected feature certification requires its source entity owner."
            )
        if (
            native_cad is not None
            and cad_records is not None
            and isinstance(owner, MeshingDomain)
            and _same_tree_content(owner, inputs.domain)
            and native_cad.covers_protected_surface(owner, cad_records, feature)
        ):
            continue
        scope = feature.scope
        identifiers = np.asarray(scope.entity_ids, dtype=np.int64)
        expected = {
            owner.source_entity_key_for_scope(scope.entity_dimension, int(identifier))
            for identifier in identifiers
        }
        matches: list[SourceFidelityCertificate] = []
        for certificate, (_, witness, _) in zip(
            certificates, inputs.scoped_fidelity, strict=True
        ):
            actual = _feature_witness_scope(witness)
            if actual == (scope.entity_dimension, expected):
                validate_source_entity_scope(
                    certificate.source, owner, scope.entity_dimension, identifiers
                )
                matches.append(certificate)
        if not matches:
            finding = MeshCertificateFinding(
                "protected_feature_coverage",
                "unresolved",
                "source_entity",
                tuple(int(value) for value in identifiers),
                detail="No continuous scoped witness covers the complete authored feature.",
            )
        elif any(
            certificate.status == "certified"
            and max(certificate.mesh_to_source_upper, certificate.source_to_mesh_upper)
            <= feature.maximum_deviation
            for certificate in matches
        ):
            continue
        else:
            status = (
                "violated"
                if any(
                    max(
                        certificate.mesh_to_source_lower, certificate.source_to_mesh_lower
                    )
                    > feature.maximum_deviation
                    for certificate in matches
                )
                else "unresolved"
            )
            finding = MeshCertificateFinding(
                "protected_feature_deviation",
                status,
                "source_entity",
                tuple(int(value) for value in identifiers),
                detail="Continuous source feature deviation does not establish the requested bound.",
            )
        (failures if feature.hard else recorded).append(finding)
    return tuple(failures), tuple(recorded)


def _acceptance_validity(
    inputs: MeshCertificationInputs,
    policy: CellMeshAuditPolicy,
    validity: CellValidityCertificate | None,
    parent: CellValidityCertificate
    | ValidatedCellValidityParent
    | tuple[CellValidityCertificate | ValidatedCellValidityParent, ...]
    | None,
    computed: ComputedCellValidity | None,
    /,
) -> tuple[
    CellValidityCertificate, ComputedCellValidity | ValidatedCellValidityParent | None
]:
    """Reuse an in-hand proof of exactly these inputs or prove with parent records."""
    validity_policy = policy.validity_policy
    if computed is not None:
        if type(computed) is not ComputedCellValidity:
            raise TypeError("computed_validity must be ComputedCellValidity or None.")
        if validity is not None or (
            parent is not None and not (type(parent) is tuple and not parent)
        ):
            raise ValueError(
                "Computed validity cannot be combined with another validity proof."
            )
        certificate = computed.certificate
        if certificate.policy_id != validity_policy.policy_id:
            raise ValueError(
                "Computed validity does not use the acceptance validity policy."
            )
        computed.require(inputs.geometry, inputs.mesh, certificate)
        return certificate, computed
    if validity is not None:
        if type(validity) is not CellValidityCertificate:
            raise TypeError("validity must be CellValidityCertificate or None.")
        if validity.policy_id != validity_policy.policy_id:
            raise ValueError(
                "An in-hand validity proof must use the acceptance validity policy."
            )
        if validity.geometry is inputs.geometry and validity.mesh is inputs.mesh:
            validated = ValidatedCellValidityParent(validity)
            return validity, validated
        validity.revalidate(inputs.geometry, mesh=inputs.mesh)
        return validity, None
    match parent:
        case None:
            parents: tuple[
                CellValidityCertificate | ValidatedCellValidityParent, ...
            ] = ()
        case CellValidityCertificate() | ValidatedCellValidityParent():
            parents = (parent,)
        case tuple():
            parents = parent
        case _:
            raise TypeError(
                "validity_parent must be CellValidityCertificate, a tuple of them, or None."
            )
    if not all(
        type(value) in (CellValidityCertificate, ValidatedCellValidityParent)
        for value in parents
    ):
        raise TypeError("validity_parent must hold validity certificates or validations.")
    # Proofs under another validity policy answer no acceptance obligation.
    computed = ComputedCellValidity(
        inputs.geometry,
        inputs.mesh,
        validity_policy,
        tuple(
            value
            for value in parents
            if (
                value.certificate
                if isinstance(value, ValidatedCellValidityParent)
                else value
            ).policy_id
            == validity_policy.policy_id
        ),
        # The PLC route selects the exact native proof of its affine
        # tetrahedra; mapped (curved) PLC geometry keeps the rational proof.
        native_affine_tetrahedra=inputs.schedule.route == "volume_plc"
        and affine_tetrahedra(inputs.mesh, inputs.geometry) is not None,
    )
    return computed.certificate, computed


def _same_fidelity_control(first: float | None, second: float | None, /) -> bool:
    """Compare canonical control values without merging signed-zero identities."""
    if first is None or second is None:
        return first is second
    return float(first).hex() == float(second).hex()


class _ComputedSurfaceAcceptance:
    """Operation-local acceptance whose proofs were actually computed here."""

    __slots__ = ("inputs", "report", "reusable", "surface_source", "validated")

    def __init__(
        self,
        inputs: MeshCertificationInputs,
        organization: NativeMeshOrganization,
        /,
        *,
        validity_parent: CellValidityCertificate
        | ValidatedCellValidityParent
        | tuple[CellValidityCertificate | ValidatedCellValidityParent, ...]
        | None,
        validated: tuple[ValidatedSourceFidelityWitness, ...],
        computed_validity: ComputedCellValidity | None = None,
    ) -> None:
        self.inputs = inputs
        self.surface_source = organization.surface_source
        # The witness validations made for exactly these operands; consumers of
        # the same operand objects reuse them instead of validating again.
        self.validated = validated
        self.reusable = validity_parent is None or (
            type(validity_parent) is tuple and len(validity_parent) == 0
        )
        self.report = MeshCertificationReport(
            inputs,
            organization=organization,
            validity_parent=validity_parent,
            computed_validity=computed_validity,
            validated=validated,
        )
        self.report.require_passed()

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("A computed surface acceptance is immutable.")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("A computed surface acceptance is immutable.")

    def __reduce_ex__(self, protocol: SupportsIndex, /) -> NoReturn:
        raise TypeError("Computed surface acceptance cannot be serialized.")

    def matches(self, inputs: MeshCertificationInputs, /) -> bool:
        original = self.inputs
        return (
            self.reusable
            and original.mesh is inputs.mesh
            and original.geometry is inputs.geometry
            and original.source is inputs.source
            and original.feature_source is inputs.feature_source
            and original.source_id == inputs.source_id
            and original.source_revision == inputs.source_revision
            and original.schedule.route == inputs.schedule.route == "surface"
            and _same_fidelity_control(
                original.fidelity_tolerance, inputs.fidelity_tolerance
            )
            and _same_fidelity_control(
                original.maximum_normal_deviation, inputs.maximum_normal_deviation
            )
            and _junction_ids(original.mesh, original.junction_vertices)
            == _junction_ids(inputs.mesh, inputs.junction_vertices)
            and _same_tree_content(original.fidelity_witness, inputs.fidelity_witness)
            and self.report.fidelity is not None
        )


def _require_bound_root_premises(
    inputs: MeshCertificationInputs,
    computed_root: ComputedLayerCoreRoot | None,
    validated_chart_parent_embedding: ValidatedGlobalEmbedding | None,
    /,
) -> None:
    """Check the exact root objects carried by in-hand source proofs."""
    if computed_root is not None:
        from .providers._native_sources import NativeLayerCoreSource

        root = inputs.layer_core_root_geometry
        if (
            type(computed_root) is not ComputedLayerCoreRoot
            or type(inputs.feature_source) is not NativeLayerCoreSource
            or root is None
        ):
            raise ValueError(
                "Computed root requires its exact layer/core source and root."
            )
        computed_root.require(
            inputs.feature_source, root.specification, root.mesh, root.geometry, root
        )
    if validated_chart_parent_embedding is not None:
        from ..geometry._mapped_reference_domain import MappedReferenceDomain

        root = inputs.layer_core_root_geometry
        if (
            type(validated_chart_parent_embedding) is not ValidatedGlobalEmbedding
            or not isinstance(inputs.domain, MappedReferenceDomain)
            or root is None
        ):
            raise ValueError("Validated chart parent requires its mapped root.")
        validated_chart_parent_embedding.require(
            root.mesh, root.geometry, validated_chart_parent_embedding.validity
        )


def _acceptance_embedding(
    inputs: MeshCertificationInputs,
    policy: CellMeshAuditPolicy,
    /,
    *,
    validity: CellValidityCertificate | None,
    validity_parent: CellValidityCertificate
    | ValidatedCellValidityParent
    | tuple[CellValidityCertificate | ValidatedCellValidityParent, ...]
    | None,
    computed_validity: ComputedCellValidity | None,
    embedding: GlobalEmbeddingCertificate | None,
    embedding_premise: NestedRestrictionPremise | None,
    validated_embedding: ValidatedGlobalEmbedding | None,
    computed_surface: _ComputedSurfaceAcceptance | None,
    fidelity_premise: ImplicitChartPremise | None,
    validated_chart_parent: ValidatedImplicitChartParent | None,
) -> tuple[
    CellValidityCertificate,
    GlobalEmbeddingCertificate,
    ValidatedGlobalEmbedding | None,
    int,
    _ComputedSurfaceAcceptance | None,
]:
    """Bind cell validity and embedding, including the requested native CAD proof."""
    validated_validity = None
    reused_embedding = False
    if validated_embedding is not None:
        if type(validated_embedding) is not ValidatedGlobalEmbedding:
            raise TypeError(
                "validated_embedding must be ValidatedGlobalEmbedding or None."
            )
        # The route may also hand over the validated embedding's own
        # certificate; that is the same proof, not another one.
        if (
            (embedding is not None and embedding is not validated_embedding.certificate)
            or embedding_premise is not None
            or validity is not None
        ):
            raise ValueError(
                "A validated embedding cannot be combined with another in-hand proof."
            )
        if computed_validity is not None and (
            computed_validity.certificate is not validated_embedding.validity
        ):
            raise ValueError("Computed validity and embedding bind different proofs.")
        if validated_embedding.validity.policy_id == policy.validity_policy.policy_id:
            embedding = validated_embedding.require(
                inputs.mesh, inputs.geometry, validated_embedding.validity
            )
            if embedding.binding.junction_vertices != _junction_ids(
                inputs.mesh, inputs.junction_vertices
            ):
                raise ValueError(
                    "Validated embedding binds another declared junction set."
                )
            validity = validated_embedding.validity
            reused_embedding = True
    if not reused_embedding:
        validity, validated_validity = _acceptance_validity(
            inputs, policy, validity, validity_parent, computed_validity
        )
    if validity is None:
        raise RuntimeError("Cell validity certificate was not produced.")
    reuse_surface = (
        type(computed_surface) is _ComputedSurfaceAcceptance
        and computed_surface.matches(inputs)
        and embedding is None
        and embedding_premise is None
        and fidelity_premise is None
        and validated_chart_parent is None
        and _same_tree_content(validity, computed_surface.report.embedding.validity)
    )
    if reuse_surface:
        if computed_surface is None:
            raise RuntimeError("Surface acceptance reuse requires computed_surface.")
        embedding = computed_surface.report.embedding
    cad_degree = 1
    cad_embedding = None
    if inputs.native_cad_surface is not None:
        from ..discretization.fem._reference import FiniteElementSpec

        element_degrees = {
            element.degree
            for element in inputs.geometry.elements
            if isinstance(element, FiniteElementSpec)
        }
        # This selects the verifier; the certificate authenticates every
        # block against that degree's complete canonical basis.
        cad_degree = 2 if 2 in element_degrees else 3 if 3 in element_degrees else 1
        if (
            cad_degree != 1
            and inputs.junction_vertices is None
            and embedding_premise is None
        ):
            if reused_embedding:
                cad_embedding = validated_embedding
            else:
                if embedding is not None:
                    embedding.require_inputs(inputs.mesh, inputs.geometry, validity)
                cad_embedding = ValidatedGlobalEmbedding(
                    inputs.mesh,
                    inputs.geometry,
                    validity,
                    validated_validity=validated_validity,
                )
                embedding = cad_embedding.certificate
    if embedding is None:
        embedding = certify_global_embedding(
            inputs.mesh,
            inputs.geometry,
            validity,
            junction_vertices=inputs.junction_vertices,
            nested_restriction=embedding_premise,
            validated_validity=validated_validity,
            tetrahedral_degree=inputs.schedule.route == "volume_plc",
        )
    else:
        embedding.require_inputs(
            inputs.mesh,
            inputs.geometry,
            validity,
            junction_vertices=inputs.junction_vertices,
        )
    return (
        validity,
        embedding,
        cad_embedding,
        cad_degree,
        computed_surface if reuse_surface else None,
    )


def _acceptance_fidelity(
    inputs: MeshCertificationInputs,
    validated: tuple[ValidatedSourceFidelityWitness, ...],
    findings: list[MeshCertificateFinding],
    /,
    *,
    embedding: GlobalEmbeddingCertificate,
    cad_embedding: ValidatedGlobalEmbedding | None,
    cad_degree: int,
    computed_surface: _ComputedSurfaceAcceptance | None,
    fidelity_premise: ImplicitChartPremise | None,
    validated_chart_parent: ValidatedImplicitChartParent | None,
    stored_main: SourceFidelityCertificate | None,
    stored_scoped: tuple[SourceFidelityCertificate, ...] | None,
) -> tuple[
    SourceFidelityCertificate | None,
    NativeCadCertificate | None,
    tuple[SourceFidelityCertificate, ...],
    _ImplicitChartHandoff | None,
]:
    """Prove source and scoped fidelity, adopting stored evidence after reproof."""
    from ..geometry.implicit._adaptive_discovery import AdaptiveImplicitSurface
    from ..geometry.implicit._source_charts import _ImplicitChartHandoff

    chart_handoff = (
        _ImplicitChartHandoff()
        if isinstance(inputs.domain, AdaptiveImplicitSurface)
        else None
    )
    fidelity = None
    native_cad = None
    if inputs.native_cad_surface is not None:
        # The native verifiers own source fidelity and material coverage.
        if not isinstance(inputs.domain, MeshingDomain):
            raise TypeError("Native CAD certification requires a MeshingDomain.")
        if inputs.fidelity_tolerance is None:
            raise ValueError("Native CAD certification requires fidelity_tolerance.")
        if inputs.native_cad_records is None:
            raise ValueError("Native CAD certification requires native_cad_records.")
        if inputs.cell_regions is None:
            raise ValueError("Native CAD proof requires its cell regions.")
        native_cad = NativeCadCertificate(
            inputs.mesh,
            inputs.geometry,
            inputs.domain,
            inputs.native_cad_surface,
            inputs.native_cad_records,
            inputs.cell_regions,
            inputs.fidelity_tolerance,
            inputs.protected_features,
            inputs.maximum_normal_deviation,
            embedding=cad_embedding if cad_degree != 1 else embedding,
            degree=cad_degree,
        )
        findings.extend(native_cad.findings)
    elif inputs.source is not None:
        if inputs.fidelity_tolerance is None:
            raise ValueError("Fidelity source requires its physical tolerance.")
        if computed_surface is not None:
            fidelity = computed_surface.report.fidelity
            if fidelity is None:
                raise RuntimeError(
                    "Reused surface acceptance lacks a source fidelity certificate."
                )
            fidelity.require_inputs(
                inputs.mesh,
                inputs.geometry,
                inputs.source,
                tolerance=inputs.fidelity_tolerance,
                maximum_normal_deviation=inputs.maximum_normal_deviation,
                witness=inputs.fidelity_witness,
            )
        else:
            fidelity = certify_source_fidelity(
                inputs.mesh,
                inputs.geometry,
                inputs.source,
                tolerance=inputs.fidelity_tolerance,
                maximum_normal_deviation=inputs.maximum_normal_deviation,
                witness=None
                if inputs.fidelity_witness is None
                else validated_fidelity_witness(
                    validated,
                    inputs.mesh,
                    inputs.geometry,
                    inputs.source,
                    inputs.fidelity_witness,
                ),
                chart_parent=fidelity_premise,
                _root_chart_handoff=chart_handoff,
                validated_chart_parent=validated_chart_parent,
            )
        if stored_main is not None:
            fidelity = stored_main.adopt_reproof(fidelity)
        findings.extend(fidelity.findings)
    scoped_certificates: list[SourceFidelityCertificate] = []
    for index, (query, witness, tolerance) in enumerate(inputs.scoped_fidelity):
        scoped_witness = validated_fidelity_witness(
            validated, inputs.mesh, inputs.geometry, query, witness
        )
        # Reuse only this operation's identical proof, not a matching claimed ID.
        if (
            fidelity is not None
            and query is inputs.source
            and witness is inputs.fidelity_witness
            and _same_fidelity_control(tolerance, inputs.fidelity_tolerance)
            and inputs.maximum_normal_deviation is None
            and (
                (fidelity_premise is None and validated_chart_parent is None)
                or (
                    # Identity-reused implicit rows are the full direct proof;
                    # nested restrictions retain different proof evidence.
                    fidelity.status == "certified"
                    and fidelity.chart_rows is not None
                    and fidelity.chart_restriction is None
                    and fidelity.chart_premise is None
                )
            )
        ):
            certificate = fidelity
        else:
            certificate = certify_source_fidelity(
                inputs.mesh,
                inputs.geometry,
                query,
                tolerance=tolerance,
                witness=scoped_witness,
            )
        if stored_scoped is not None:
            certificate = stored_scoped[index].adopt_reproof(certificate)
        scoped_certificates.append(certificate)
    scoped = tuple(scoped_certificates)
    for certificate in scoped:
        findings.extend(certificate.findings)
    return fidelity, native_cad, scoped, chart_handoff


def _acceptance_coverage(
    inputs: MeshCertificationInputs,
    embedding: GlobalEmbeddingCertificate,
    findings: list[MeshCertificateFinding],
    /,
    *,
    native_cad: NativeCadCertificate | None,
    fidelity: SourceFidelityCertificate | None,
    chart_handoff: _ImplicitChartHandoff | None,
    computed_root: ComputedLayerCoreRoot | None,
    validated_chart_parent_embedding: ValidatedGlobalEmbedding | None,
) -> DomainCoverageCertificate | None:
    """Establish material coverage only on an established global embedding."""
    if inputs.domain is None or native_cad is not None:
        return None
    if inputs.cell_regions is None:
        raise ValueError("Domain coverage requires its material assignments.")
    if embedding.status != "certified":
        findings.append(
            MeshCertificateFinding(
                "domain_embedding_premise",
                "unresolved",
                "mesh",
                detail="Material coverage requires an established global target embedding.",
            )
        )
        return None
    from ..geometry._mapped_reference_domain import MappedReferenceDomain

    chart_parent = None
    root = inputs.layer_core_root_geometry
    if isinstance(inputs.domain, MappedReferenceDomain) and root is not None:
        from .providers._native_sources import NativeLayerCoreSource

        if type(inputs.feature_source) is not NativeLayerCoreSource:
            raise ValueError("Mapped chart parent requires its actual layer/core source.")
        if computed_root is None:
            root.require_current(inputs.feature_source, root.specification)
        chart_parent = (root.mesh, root.geometry)
    coverage_source, coverage_fidelity = _coverage_operands(inputs, fidelity)
    root_charts = None if chart_handoff is None else chart_handoff.root_charts
    if root_charts is not None and (
        coverage_source is not root_charts.source
        or root_charts._surface is not inputs.domain
        or coverage_fidelity is None
        or coverage_fidelity.witness is not root_charts.witness
    ):
        root_charts = None
    coverage = certify_domain_coverage(
        inputs.mesh,
        inputs.geometry,
        inputs.domain,
        inputs.cell_regions,
        embedding=embedding,
        source=coverage_source,
        fidelity=coverage_fidelity,
        source_coverage_witness=inputs.source_coverage_witness,
        root_charts=root_charts,
        chart_parent=chart_parent,
        _validated_parent_embedding=validated_chart_parent_embedding,
        tetrahedral_degree=inputs.schedule.route == "volume_plc",
    )
    findings.extend(coverage.findings)
    return coverage


@final
class MeshCertificationReport(StrictModule, NonTrainableState):
    """Computed acceptance, retaining its source premises for independent renewal.

    Audit flags supplied by a caller are not premises. Construction reruns the
    audit and composes embedding, source fidelity, material coverage, and feature
    checks. Unsupported mathematical proofs remain explicit unresolved findings.
    """

    inputs: MeshCertificationInputs
    audit_policy: CellMeshAuditPolicy
    boundary: SurfaceModel | None
    patches: tuple[MeshPatch, ...]
    zones: tuple[MeshZone, ...]
    labels: tuple[MeshLabel, ...]
    attributes: tuple[MeshAttribute, ...]
    associations: tuple[GeometryAssociation, ...]
    multiregion_surface: MultiRegionSurfaceTopology | None
    multiregion_evidence: MultiRegionSurfaceEvidence | None
    audit: CellMeshAuditReport
    embedding: GlobalEmbeddingCertificate
    coverage: DomainCoverageCertificate | None
    fidelity: SourceFidelityCertificate | None
    native_cad: NativeCadCertificate | None
    scoped_fidelity: tuple[SourceFidelityCertificate, ...]
    findings: tuple[MeshCertificateFinding, ...]
    recorded: tuple[MeshCertificateFinding, ...]
    status: MeshCertificateStatus = eqx.field(static=True)
    report_id: str = eqx.field(static=True)

    def __init__(
        self,
        inputs: MeshCertificationInputs,
        /,
        *,
        audit_policy: CellMeshAuditPolicy | None = None,
        organization: NativeMeshOrganization | None = None,
        embedding: GlobalEmbeddingCertificate | None = None,
        embedding_premise: NestedRestrictionPremise | None = None,
        validated: tuple[ValidatedSourceFidelityWitness, ...] = (),
        fidelity_premise: ImplicitChartPremise | None = None,
        validated_chart_parent: ValidatedImplicitChartParent | None = None,
        validity: CellValidityCertificate | None = None,
        validity_parent: CellValidityCertificate
        | ValidatedCellValidityParent
        | tuple[CellValidityCertificate | ValidatedCellValidityParent, ...]
        | None = None,
        computed_validity: ComputedCellValidity | None = None,
        computed_surface: _ComputedSurfaceAcceptance | None = None,
        validated_embedding: ValidatedGlobalEmbedding | None = None,
        computed_root: ComputedLayerCoreRoot | None = None,
        _validated_chart_parent_embedding: ValidatedGlobalEmbedding | None = None,
        stored_fidelity: tuple[
            SourceFidelityCertificate | None, tuple[SourceFidelityCertificate, ...]
        ]
        | None = None,
    ) -> None:
        """Compute acceptance from ``inputs``.

        ``embedding`` is an optional prepared global-embedding certificate. It
        is reused only after it is shown to bind these exact mesh, coordinate
        map, local-validity and junction inputs; otherwise it is computed here,
        from ``embedding_premise`` (a certified source embedding and the exact
        nested transition to this mesh) when that theorem's premises hold.
        ``fidelity_premise`` offers the source-fidelity proof a certified parent
        certificate (implicit-chart identity reuse and chart restriction).
        ``validated`` holds fidelity-witness validations already made for the
        retained mesh, coordinate map and source objects of ``inputs``, as
        returned by ``inputs.require_current``; those are not repeated.
        ``validity`` is a cell-validity certificate already computed for exactly
        these mesh and coordinate map under the acceptance validity policy; it
        is required current and reused. Otherwise local validity is proved,
        reusing the cell proofs of ``validity_parent`` certificates of the
        acceptance validity policy for identical exact cell maps.
        ``stored_fidelity`` is used only when restoring a stored report: its
        ``(fidelity, scoped_fidelity)`` certificates are adopted in place of
        each recomputed certificate once that recomputation reproduces them
        (:meth:`SourceFidelityCertificate.adopt_reproof`), so bound-limit
        decisions taken at generation are not re-decided on this platform's
        floats.
        """
        if not isinstance(inputs, MeshCertificationInputs):
            raise TypeError("inputs must be MeshCertificationInputs.")
        stored_main, stored_scoped = (
            (None, ()) if stored_fidelity is None else stored_fidelity
        )
        if stored_fidelity is not None and (
            (stored_main is None)
            != (inputs.source is None or inputs.native_cad_surface is not None)
            or len(stored_scoped) != len(inputs.scoped_fidelity)
            or any(
                type(value) is not SourceFidelityCertificate
                for value in (
                    *(() if stored_main is None else (stored_main,)),
                    *stored_scoped,
                )
            )
        ):
            raise ValueError(
                "Stored fidelity proofs must align with the certification inputs."
            )
        if organization is not None and not isinstance(
            organization, NativeMeshOrganization
        ):
            raise TypeError("organization must be NativeMeshOrganization or None.")
        if embedding is not None and not isinstance(
            embedding, GlobalEmbeddingCertificate
        ):
            raise TypeError("embedding must be GlobalEmbeddingCertificate or None.")
        if validity is not None and validity_parent is not None:
            raise ValueError("Pass either an in-hand validity proof or its parents.")
        _require_bound_root_premises(
            inputs, computed_root, _validated_chart_parent_embedding
        )
        _require_route_geometry(inputs)
        organization_ = NativeMeshOrganization() if organization is None else organization
        if inputs.native_cad_records is not None:
            inputs.native_cad_records.require_associations(
                inputs.mesh, organization_.associations
            )
        multiregion = _multiregion_proof(inputs, organization_)
        policy = (
            _acceptance_audit_policy(inputs, multiregion)
            if audit_policy is None
            else audit_policy
        )
        validated_ = inputs.require_current(
            inputs.mesh,
            inputs.geometry,
            domain=inputs.domain,
            source=inputs.source,
            validated=validated,
        )
        validity, embedding, cad_embedding, cad_degree, reused_surface = (
            _acceptance_embedding(
                inputs,
                policy,
                validity=validity,
                validity_parent=validity_parent,
                computed_validity=computed_validity,
                embedding=embedding,
                embedding_premise=embedding_premise,
                validated_embedding=validated_embedding,
                computed_surface=computed_surface,
                fidelity_premise=fidelity_premise,
                validated_chart_parent=validated_chart_parent,
            )
        )
        audit = audit_cell_mesh(
            inputs.mesh,
            inputs.geometry,
            policy=policy,
            boundary=organization_.boundary,
            patches=organization_.patches,
            zones=organization_.zones,
            labels=organization_.labels,
            attributes=organization_.attributes,
            associations=organization_.associations,
            validity=validity,
            global_embedding=embedding,
            validated_fidelity=validated_,
            association_source=inputs.feature_source,
            layer_core_root_geometry=inputs.layer_core_root_geometry,
            certification_inputs=inputs,
            computed_root=computed_root,
            tetrahedral_degree=inputs.schedule.route == "volume_plc",
        )
        findings = list(_audit_findings(inputs, audit, multiregion))
        findings.extend(embedding.findings)
        fidelity, native_cad, scoped, chart_handoff = _acceptance_fidelity(
            inputs,
            validated_,
            findings,
            embedding=embedding,
            cad_embedding=cad_embedding,
            cad_degree=cad_degree,
            computed_surface=reused_surface,
            fidelity_premise=fidelity_premise,
            validated_chart_parent=validated_chart_parent,
            stored_main=stored_main,
            stored_scoped=None if stored_fidelity is None else stored_scoped,
        )
        coverage = _acceptance_coverage(
            inputs,
            embedding,
            findings,
            native_cad=native_cad,
            fidelity=fidelity,
            chart_handoff=chart_handoff,
            computed_root=computed_root,
            validated_chart_parent_embedding=_validated_chart_parent_embedding,
        )
        feature_findings, recorded = _feature_findings(inputs, scoped, native_cad)
        findings.extend(feature_findings)
        self.inputs = inputs
        self.audit_policy = policy
        self.boundary = organization_.boundary
        self.patches = organization_.patches
        self.zones = organization_.zones
        self.labels = organization_.labels
        self.attributes = organization_.attributes
        self.associations = organization_.associations
        self.multiregion_surface = organization_.multiregion_surface
        self.multiregion_evidence = multiregion
        self.audit = audit
        self.embedding = embedding
        self.coverage = coverage
        self.fidelity = fidelity
        self.native_cad = native_cad
        self.scoped_fidelity = scoped
        self.findings = tuple(
            sorted(
                {value.finding_id: value for value in findings}.values(),
                key=lambda value: value.finding_id,
            )
        )
        self.recorded = recorded
        self.status = certificate_status(self.findings)
        self.report_id = self._identity()

    def _identity(self) -> str:
        return canonical_fingerprint(
            {
                "kind": "mesh-certification-report",
                "inputs": self.inputs.request_id,
                "audit": self.audit.report_id,
                "multiregion": None
                if self.multiregion_evidence is None
                else self.multiregion_evidence.evidence_id,
                "embedding": self.embedding.certificate_id,
                "coverage": None
                if self.coverage is None
                else self.coverage.certificate_id,
                "fidelity": None
                if self.fidelity is None
                else self.fidelity.certificate_id,
                **(
                    {}
                    if self.native_cad is None
                    else {"native_cad": self.native_cad.certificate_id}
                ),
                "scoped_fidelity": tuple(
                    value.certificate_id for value in self.scoped_fidelity
                ),
                "findings": tuple(value.finding_id for value in self.findings),
                "recorded": tuple(value.finding_id for value in self.recorded),
                "status": self.status,
            }
        )

    @property
    def passed(self) -> bool:
        return self.status == "certified"

    def _require_native_cad_binding(self, inputs: MeshCertificationInputs, /) -> None:
        witness, records = inputs.native_cad_surface, inputs.native_cad_records
        if self.native_cad is None:
            if witness is not None or records is not None:
                raise ValueError("Mesh acceptance lost its native CAD certificate.")
            return
        if witness is None or records is None:
            raise ValueError("Native CAD certificate lost its witness or records.")
        self.native_cad.require_binding(witness, records, inputs.geometry_id)

    def require_passed(self) -> None:
        if (
            self.status != certificate_status(self.findings)
            or self.report_id != self._identity()
        ):
            raise ValueError(
                "Mesh acceptance status and identity must match its retained evidence."
            )
        self._require_native_cad_binding(self.inputs)
        if not self.passed:
            raise MeshingFailure(
                MeshingFailureCategory.AUDIT_FAILED,
                "; ".join(
                    f"{value.check}: {value.status}"
                    + (f": {value.detail}" if value.detail else "")
                    for value in self.findings
                ),
                stage="mesh_certification",
                entity_ids=tuple(
                    sorted(
                        {
                            identifier
                            for value in self.findings
                            for identifier in value.entity_ids
                        }
                    )
                ),
            )

    def require_premises(
        self,
        inputs: MeshCertificationInputs,
        /,
        *,
        audit_policy: CellMeshAuditPolicy,
        organization: NativeMeshOrganization,
    ) -> None:
        """Refuse a stored report whose identity-bound claims differ from its premises.

        A restore calls this before replaying any proof: every compared value is
        a content identity determined by ``inputs`` and ``organization`` alone
        (request, mesh and map bindings, junctions, source revisions, coverage
        region IDs and occurrence paths, material assignment, organization IDs,
        report identity). Passing accepts nothing; acceptance is recomputed
        afterwards from the same premises.
        """
        if not isinstance(inputs, MeshCertificationInputs):
            raise TypeError("inputs must be MeshCertificationInputs.")
        if not isinstance(audit_policy, CellMeshAuditPolicy):
            raise TypeError("audit_policy must be CellMeshAuditPolicy.")
        if not isinstance(organization, NativeMeshOrganization):
            raise TypeError("organization must be NativeMeshOrganization.")
        if (
            self.status != certificate_status(self.findings)
            or self.report_id != self._identity()
        ):
            raise ValueError(
                "Stored mesh acceptance status and identity differ from its retained evidence."
            )
        if self.inputs.request_id != inputs.request_id or not _same_tree_content(
            self.audit_policy, audit_policy
        ):
            raise ValueError(
                "Stored mesh acceptance differs from its rebuilt request or audit policy."
            )
        if inputs.native_cad_records is not None:
            records = inputs.native_cad_records
            records.require_associations(inputs.mesh, organization.associations)
            if self.associations is not organization.associations:
                records.require_associations(inputs.mesh, self.associations)
        stored = (
            None if self.boundary is None else self.boundary.model_id,
            tuple(value.patch_id for value in self.patches),
            tuple(value.zone_id for value in self.zones),
            tuple(value.label_id for value in self.labels),
            tuple(value.attribute_id for value in self.attributes),
            tuple(value.association_id for value in self.associations),
            None
            if self.multiregion_surface is None
            else self.multiregion_surface.lineage_id,
        )
        rebuilt = (
            None if organization.boundary is None else organization.boundary.model_id,
            tuple(value.patch_id for value in organization.patches),
            tuple(value.zone_id for value in organization.zones),
            tuple(value.label_id for value in organization.labels),
            tuple(value.attribute_id for value in organization.attributes),
            tuple(value.association_id for value in organization.associations),
            None
            if organization.multiregion_surface is None
            else organization.multiregion_surface.lineage_id,
        )
        if stored != rebuilt:
            raise ValueError(
                "Stored mesh acceptance differs from its rebuilt organization."
            )
        mesh, geometry = inputs.mesh, inputs.geometry
        binding = self.embedding.binding
        if (
            binding.mesh_id != mesh.mesh_id
            or binding.topology_id != mesh.topology_id
            or binding.geometry_layout_id != geometry.geometry_layout_id
            or binding.geometry_id != cell_geometry_id(geometry)
            or binding.junction_vertices != _junction_ids(mesh, inputs.junction_vertices)
        ):
            raise ValueError(
                "Stored global embedding binds another mesh, coordinate map, or junction set."
            )
        native = inputs.native_cad_surface is not None
        if (
            (inputs.source is not None and not native) != (self.fidelity is not None)
            or native != (self.native_cad is not None)
            or len(inputs.scoped_fidelity) != len(self.scoped_fidelity)
        ):
            raise ValueError("Stored source fidelity differs from its rebuilt premises.")
        self._require_native_cad_binding(inputs)
        if (
            self.fidelity is not None
            and inputs.source is not None
            and (
                self.fidelity.binding.source_id,
                self.fidelity.binding.source_revision,
            )
            != (inputs.source.source_id, inputs.source.source_revision)
        ):
            raise ValueError("Stored source fidelity binds another source revision.")
        self._require_coverage_premises(inputs)

    def _require_coverage_premises(self, inputs: MeshCertificationInputs, /) -> None:
        coverage = self.coverage
        domain = inputs.domain
        if (
            domain is None
            or self.embedding.status != "certified"
            or inputs.native_cad_surface is not None
        ):
            if coverage is not None:
                raise ValueError(
                    "Stored material coverage has no admissible domain or embedding premise."
                )
            return
        if coverage is None or inputs.cell_regions is None:
            raise ValueError(
                "Stored mesh acceptance omitted its material coverage proof."
            )
        coverage_source, _ = _coverage_operands(inputs, self.fidelity)
        witness = inputs.source_coverage_witness
        stored_witness = coverage.source_coverage_witness
        if (
            coverage.domain_id != domain.domain_id
            or coverage.source_id != domain.source_id
            or coverage.region_ids != tuple(domain.region_ids)
            or coverage.region_occurrence_paths
            != coverage_region_occurrence_paths(domain)
            or coverage.embedding_certificate_id != self.embedding.certificate_id
            or (None if coverage.source is None else coverage.source.source_id)
            != (None if coverage_source is None else coverage_source.source_id)
            or (None if coverage.source is None else coverage.source.source_revision)
            != (None if coverage_source is None else coverage_source.source_revision)
            or (None if stored_witness is None else stored_witness.witness_id)
            != (None if witness is None else witness.witness_id)
        ):
            raise ValueError(
                "Stored material coverage differs from its rebuilt domain, regions, source, or witness."
            )
        regions = np.asarray(inputs.cell_regions)
        if regions.dtype.kind not in "iu" or not np.array_equal(
            regions, np.asarray(coverage.cell_regions)
        ):
            raise ValueError(
                "Stored material coverage binds another dense region assignment."
            )

    def require_current(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        /,
        *,
        validated: tuple[ValidatedSourceFidelityWitness, ...] = (),
    ) -> tuple[ValidatedSourceFidelityWitness, ...]:
        """Require this computed acceptance to answer ``mesh`` and ``geometry``.

        Nothing is recomputed: the retained inputs must be current for these
        operands (their fidelity witnesses are validated, and the validations
        returned for reuse on the same operands), the report must have passed,
        and its status, identity and every identity-bound claim must match its
        retained premises (:meth:`require_premises`). :meth:`revalidate`
        recomputes the proofs instead. ``validated`` reuses only witness
        validations bound to the identical current operands; all report
        premise and passed checks still run.
        """
        validated_ = self.inputs.require_current(
            mesh,
            geometry,
            domain=self.inputs.domain,
            source=self.inputs.source,
            validated=validated,
        )
        self.require_premises(
            self.inputs,
            audit_policy=self.audit_policy,
            organization=NativeMeshOrganization(
                boundary=self.boundary,
                patches=self.patches,
                zones=self.zones,
                labels=self.labels,
                attributes=self.attributes,
                associations=self.associations,
                multiregion_surface=self.multiregion_surface,
            ),
        )
        self.require_passed()
        return validated_

    def revalidate(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        /,
        *,
        embedding: GlobalEmbeddingCertificate | None = None,
    ) -> None:
        """Recompute scientific acceptance; stored identities are not proof authority.

        ``embedding`` may supply an in-hand global-embedding certificate; it is
        reused only when it binds exactly the current inputs, and every other
        proof obligation is recomputed.
        """
        validated = self.inputs.require_current(
            mesh, geometry, domain=self.inputs.domain, source=self.inputs.source
        )
        renewed = MeshCertificationReport(
            self.inputs,
            audit_policy=self.audit_policy,
            organization=NativeMeshOrganization(
                boundary=self.boundary,
                patches=self.patches,
                zones=self.zones,
                labels=self.labels,
                attributes=self.attributes,
                associations=self.associations,
                multiregion_surface=self.multiregion_surface,
            ),
            embedding=embedding,
            embedding_premise=self.embedding.nested_restriction_premise,
            fidelity_premise=None
            if self.fidelity is None
            else self.fidelity.chart_premise,
            validated=validated,
        )
        if not _same_tree_content(self, renewed):
            raise ValueError(
                "Stored mesh acceptance does not reproduce its actual scientific inputs."
            )


__all__ = ["MeshCertificationReport"]
