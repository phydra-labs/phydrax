#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Shared host-side conversion, indexing, and certification helpers for external providers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from jax.typing import ArrayLike

from ...discretization import CellGeometrySpec, CellMesh
from ...discretization._cell_geometry_validity import CellValidityStatus
from .._association import BRepAssociationTransfer, GeometryAssociation
from .._audit import (
    audit_cell_mesh,
    CellMeshAuditDisposition,
    CellMeshAuditPolicy,
    CellMeshAuditReport,
)
from .._canonical import certify_cell_mesh
from .._contracts import MeshingFailure, MeshingFailureCategory
from .._organization import MeshAttribute, MeshLabel, MeshPatch, MeshZone
from .._result import CellMeshingResult
from .._scope import MeshingEntityKind, MeshingScope
from .._trace import (
    MeshingDiagnostic,
    MeshingDiagnosticSeverity,
    MeshingStageKind,
    MeshingStageReport,
    MeshingStageStatus,
)


def _conversion(message: str, /, *, stage: str = "") -> MeshingFailure:
    """Construct a conversion-failed MeshingFailure with optional stage."""
    return MeshingFailure(MeshingFailureCategory.CONVERSION_FAILED, message, stage=stage)


def _require_affine(
    source: CellMeshingResult,
    /,
    *,
    message: str,
    stage: str = "",
) -> None:
    """Require purely vertex-linear affine geometry on ``source``."""
    affine = CellGeometrySpec.affine(source.mesh)
    if (
        affine.geometry_layout_id != source.geometry.geometry_layout_id
        or not np.array_equal(
            np.asarray(source.geometry.coordinates), np.asarray(source.mesh.coordinates)
        )
    ):
        raise MeshingFailure(
            MeshingFailureCategory.UNSUPPORTED_CAPABILITY,
            message,
            stage=stage,
        )


def _entity_scope(
    mesh: CellMesh, dimension: int, identifiers: ArrayLike, /
) -> MeshingScope:
    """Bind entity IDs to one topological dimension of ``mesh``."""
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        mesh.entity_set(dimension).entity_set_id,
        identifiers,
    )


def _rows_of(
    identifiers: np.ndarray,
    requested: ArrayLike,
    /,
    *,
    order: np.ndarray | None = None,
    verify: bool = True,
) -> np.ndarray:
    """Row index in unique ``identifiers`` for each entry in ``requested``."""
    wanted = np.asarray(requested, dtype=np.int64)
    if wanted.size == 0:
        return np.zeros(0, dtype=np.int64)
    if identifiers.size == 0:
        if verify:
            raise ValueError("A scope names entities outside the source mesh.")
        return np.zeros(0, dtype=np.int64)
    sort_order = np.argsort(identifiers, kind="stable") if order is None else order
    located = np.minimum(
        np.searchsorted(identifiers, wanted, sorter=sort_order),
        identifiers.size - 1,
    )
    rows = sort_order[located]
    if verify and not np.array_equal(identifiers[rows], wanted):
        raise ValueError("A scope names entities outside the source mesh.")
    return rows


def _void_row_keys(rows: np.ndarray, /, *, presorted: bool) -> np.ndarray:
    prepared = np.asarray(rows, dtype=np.int64)
    if not presorted:
        prepared = np.sort(prepared, axis=1)
    contiguous = np.ascontiguousarray(prepared)
    width = contiguous.shape[1]
    return contiguous.view(np.dtype((np.void, width * 8))).reshape(-1)


@dataclass(frozen=True, slots=True)
class _FacetIndex:
    """Pre-sorted facet vertex-row index supporting O(Q log F) lookups."""

    width: int
    sorted_keys: np.ndarray
    order: np.ndarray

    @classmethod
    def from_rows(cls, table: np.ndarray, /, *, presorted: bool = False) -> _FacetIndex:
        rows = np.asarray(table, dtype=np.int64)
        if rows.ndim != 2:
            raise ValueError("Facet table must be two-dimensional.")
        width = rows.shape[1]
        if rows.shape[0] == 0:
            empty = np.empty(0, dtype=np.dtype((np.void, width * 8)))
            return cls(width, empty, np.zeros(0, dtype=np.int64))
        keys = _void_row_keys(rows, presorted=presorted)
        order = np.argsort(keys, kind="stable")
        return cls(width, keys[order], order)

    def locate(self, queries: np.ndarray, /, *, presorted: bool = False) -> np.ndarray:
        """Row index of each query in the indexed table, or -1 if absent."""
        query_rows = np.asarray(queries, dtype=np.int64)
        if query_rows.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        if self.sorted_keys.size == 0:
            return np.full(query_rows.shape[0], -1, dtype=np.int64)
        if query_rows.ndim != 2 or query_rows.shape[1] != self.width:
            raise ValueError("Facet queries must match the indexed facet width.")
        query_keys = _void_row_keys(query_rows, presorted=presorted)
        # side="right" - 1 preserves last-row precedence if duplicates exist.
        positions = np.searchsorted(self.sorted_keys, query_keys, side="right") - 1
        clamped = np.maximum(positions, 0)
        matched = (positions >= 0) & (self.sorted_keys[clamped] == query_keys)
        return np.where(matched, self.order[clamped], -1).astype(np.int64)


def _row_positions(
    table: np.ndarray,
    queries: np.ndarray,
    /,
    *,
    presorted: bool = False,
) -> np.ndarray:
    """Row index of each query in ``table`` (unordered vertex sets), or -1."""
    query_rows = np.asarray(queries, dtype=np.int64)
    if query_rows.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    return _FacetIndex.from_rows(table, presorted=presorted).locate(
        query_rows, presorted=presorted
    )


def _provisional_audit_policy(policy: CellMeshAuditPolicy, /) -> CellMeshAuditPolicy:
    skip = CellMeshAuditDisposition.SKIP
    return CellMeshAuditPolicy(
        unused_entities=policy.unused_entities,
        require_complete_association=False,
        minimum_measure=policy.minimum_measure,
        minimum_mean_ratio=policy.minimum_mean_ratio,
        maximum_aspect_ratio=policy.maximum_aspect_ratio,
        coincident_vertices=skip,
        coincident_vertex_tolerance=policy.coincident_vertex_tolerance,
        duplicate_cells=skip,
        nonmanifold=skip,
        inconsistent_orientation=skip,
        watertight_boundary=skip,
        self_intersection=skip,
        invalid_geometry=policy.invalid_geometry,
        unresolved=policy.unresolved,
        validity_policy=policy.validity_policy,
    )


def _certification_stages(
    source_mesh_id: str,
    canonical: CellMesh,
    geometry: CellGeometrySpec,
    audit: CellMeshAuditReport,
    compliance_id: str,
    /,
) -> tuple[MeshingStageReport, ...]:
    findings = audit.recorded
    audit_status = MeshingStageStatus.WARNING if findings else MeshingStageStatus.PASSED
    audit_diagnostics = (
        (
            MeshingDiagnostic(
                MeshingDiagnosticSeverity.WARNING,
                "Accepted audit findings: " + "; ".join(findings),
            ),
        )
        if findings
        else ()
    )
    return (
        MeshingStageReport(
            MeshingStageKind.CANONICALIZATION,
            MeshingStageStatus.PASSED,
            input_ids=(source_mesh_id,),
            output_ids=(canonical.mesh_id,),
        ),
        MeshingStageReport(
            MeshingStageKind.QUALITY_EVALUATION,
            MeshingStageStatus.PASSED,
            input_ids=(canonical.mesh_id,),
            output_ids=(audit.quality.report_id,),
        ),
        MeshingStageReport(
            MeshingStageKind.GEOMETRY_AUDIT,
            audit_status,
            input_ids=(geometry.geometry_layout_id,),
            output_ids=(audit.validity.certificate_id,),
            diagnostics=audit_diagnostics,
        ),
        MeshingStageReport(
            MeshingStageKind.TOPOLOGY_AUDIT,
            audit_status,
            input_ids=(canonical.topology_id,),
            output_ids=(audit.report_id,),
            diagnostics=audit_diagnostics,
        ),
        MeshingStageReport(
            MeshingStageKind.SPECIFICATION_COMPLIANCE,
            MeshingStageStatus.PASSED,
            input_ids=(canonical.mesh_id,),
            output_ids=(compliance_id,),
        ),
    )


def _certify_adapted_mesh(
    source: CellMeshingResult,
    mesh: CellMesh,
    /,
    *,
    audit_policy: CellMeshAuditPolicy | None = None,
    patches: tuple[MeshPatch, ...] = (),
    zones: tuple[MeshZone, ...] = (),
    labels: tuple[MeshLabel, ...] = (),
    attributes: tuple[MeshAttribute, ...] = (),
    transfer: BRepAssociationTransfer | None = None,
) -> tuple[
    CellMeshingResult,
    CellMeshAuditReport,
    tuple[GeometryAssociation, ...],
    tuple[MeshingStageReport, ...],
]:
    """Certify an adapted mesh once, reusing quality/validity when re-deriving B-Rep associations."""
    if transfer is None or not source.associations:
        certified = certify_cell_mesh(
            mesh,
            source.coordinate_contract,
            audit_policy=audit_policy,
            patches=patches,
            zones=zones,
            labels=labels,
            attributes=attributes,
        )
        return certified, certified.audit, (), certified.trace.stages

    policy = CellMeshAuditPolicy() if audit_policy is None else audit_policy
    # Compute canonicalization, quality evaluation, and Bernstein validity once
    # before re-deriving associations, then run the full topology and
    # association audit once reusing the verified quality and validity proof.
    provisional = certify_cell_mesh(
        mesh,
        source.coordinate_contract,
        audit_policy=_provisional_audit_policy(policy),
        patches=patches,
        zones=zones,
        labels=labels,
        attributes=attributes,
    )
    associations = transfer.rederive(source, provisional)
    audit = audit_cell_mesh(
        provisional.mesh,
        provisional.geometry,
        provisional.quality.evaluation,
        policy=policy,
        patches=patches,
        zones=zones,
        labels=labels,
        attributes=attributes,
        associations=associations,
        validity=provisional.audit.validity,
    )
    if not audit.passed:
        uncertified = (
            np.asarray(audit.validity.status) != CellValidityStatus.CERTIFIED_VALID
        )
        cell_ids = np.concatenate(
            [
                np.asarray(block.global_ids, dtype=np.int64)
                for block in provisional.mesh.blocks
            ]
        )
        raise MeshingFailure(
            MeshingFailureCategory.AUDIT_FAILED,
            "; ".join(audit.issues),
            stage=MeshingStageKind.GEOMETRY_AUDIT.value,
            entity_ids=(
                tuple(int(value) for value in cell_ids[uncertified])
                if np.any(uncertified)
                else audit.quality.worst_cell_global_ids
            ),
        )
    stages = _certification_stages(
        mesh.mesh_id,
        provisional.mesh,
        provisional.geometry,
        audit,
        provisional.compliance.report_id,
    )
    return provisional, audit, associations, stages


__all__ = [
    "_FacetIndex",
    "_certify_adapted_mesh",
    "_conversion",
    "_entity_scope",
    "_require_affine",
    "_row_positions",
    "_rows_of",
]
