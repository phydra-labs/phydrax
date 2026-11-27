#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Canonical B-Rep healing policy, evidence records, defects, and exact shell repair."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import isfinite
from numbers import Real
from typing import final, Literal, TypeAlias

import equinox as eqx
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...geometry.brep._boolean_core import PeriodicPCurve
from ...geometry.brep._constructors import (
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ...geometry.brep._measure import brep_shell_volume_sign
from ...geometry.brep._model import BRepGeometry, BRepModel
from ...geometry.brep._patches import (
    BSplineCurve,
    CircleCurve,
    CylinderPatch,
    LineCurve,
    PlanePatch,
    SurfaceIsoparametricCurve,
)
from ...geometry.surface._repair import SurfaceRepairPolicy
from ...typing import checked, parse
from .._cad_policy import (
    CadInterchangeError,
    CadRefusal,
    refuse,
)
from .._cad_stage import CadStage, StagedCoedge
from .._report import AdapterLoss


type _Point3 = tuple[Fraction, Fraction, Fraction]
type _Plane = tuple[_Point3, _Point3, int]
type _ConvexShell = tuple[
    tuple[_Point3, ...],
    tuple[_Plane, ...],
    tuple[tuple[_Point3, _Point3], ...],
]

BRepHealingAction: TypeAlias = Literal[
    "preserved",
    "pcurve-recovered",
    "vertex-merged",
    "edge-stitched",
    "micro-edge-collapsed",
    "sliver-face-removed",
    "seam-normalized",
    "shell-oriented",
    "face-capped",
    "refused",
]

BRepHealingDefectKind: TypeAlias = Literal[
    "vertex-gap",
    "edge-gap",
    "open-edge",
    "pcurve-recovery-failed",
    "micro-edge-uncollapsed",
    "sliver-face-unremoved",
    "seam-unresolved",
    "shell-orientation-unresolved",
    "cap-unresolved",
    "tolerance-exceeded",
    "irrecoverable-topology",
]

BRepHealingEntityKind: TypeAlias = Literal[
    "vertex",
    "edge",
    "coedge",
    "face",
    "shell",
    "solid",
]

_MESH_FALLBACK_GUIDANCE = (
    "Use handoff_unhealed_brep_to_surface_mesh(failure.stage, tolerance=...) "
    "followed by phydrax.geometry.surface.repair_surface_mesh or "
    "phydrax.meshing.SurfaceEnvelopeSource for irreparably dirty geometry."
)


def _require_bool(value: object, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {value!r}")
    return value


def _require_nonnegative_finite(value: object, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real; got {value!r}")
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative; got {value!r}")
    return result


def _require_nonnegative_int(value: object, name: str, /) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int):
        raise TypeError(f"{name} must be a nonnegative int; got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative; got {value!r}")
    return value


def _effective_healing_tol(stage: CadStage, policy: BRepHealingPolicy, /) -> float:
    """Authoritative absolute healing tolerance (never inflated by large part scale)."""
    if policy.max_healing_tolerance > 0.0:
        return float(policy.max_healing_tolerance)
    return float(stage.tolerance)


# ------------------------------------------------------- Policy & Evidence API


@final
class BRepHealingPolicy(StrictModule, NonTrainableState):
    """Canonical opt-in, displacement-bounded B-Rep healing policy.

    Every destructive or geometry-moving switch defaults to ``False`` and
    ``max_healing_tolerance`` defaults to ``0.0`` so default construction is a
    zero-displacement audit policy. Enabling any geometry-moving switch requires
    a strictly positive finite ``max_healing_tolerance``.
    """

    add_missing_seams: bool = eqx.field(static=True)
    reverse_inverted_shells: bool = eqx.field(static=True)
    orient_face_senses: bool = eqx.field(static=True)
    recover_general_pcurves: bool = eqx.field(static=True)
    stitch_gapped_topology: bool = eqx.field(static=True)
    collapse_micro_edges: bool = eqx.field(static=True)
    min_edge_length: float = eqx.field(static=True)
    remove_sliver_faces: bool = eqx.field(static=True)
    normalize_periodic_seams: bool = eqx.field(static=True)
    orient_general_shells: bool = eqx.field(static=True)
    cap_missing_faces: bool = eqx.field(static=True)
    max_healing_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        add_missing_seams: bool = False,
        reverse_inverted_shells: bool = False,
        orient_face_senses: bool = False,
        recover_general_pcurves: bool = False,
        stitch_gapped_topology: bool = False,
        collapse_micro_edges: bool = False,
        min_edge_length: float = 0.0,
        remove_sliver_faces: bool = False,
        normalize_periodic_seams: bool = False,
        orient_general_shells: bool = False,
        cap_missing_faces: bool = False,
        max_healing_tolerance: float = 0.0,
    ) -> None:
        add_seams = _require_bool(
            add_missing_seams, "BRepHealingPolicy.add_missing_seams"
        )
        rev_shells = _require_bool(
            reverse_inverted_shells, "BRepHealingPolicy.reverse_inverted_shells"
        )
        orient_faces = _require_bool(
            orient_face_senses, "BRepHealingPolicy.orient_face_senses"
        )
        rec_pcurves = _require_bool(
            recover_general_pcurves, "BRepHealingPolicy.recover_general_pcurves"
        )
        stitch = _require_bool(
            stitch_gapped_topology, "BRepHealingPolicy.stitch_gapped_topology"
        )
        collapse = _require_bool(
            collapse_micro_edges, "BRepHealingPolicy.collapse_micro_edges"
        )
        slivers = _require_bool(
            remove_sliver_faces, "BRepHealingPolicy.remove_sliver_faces"
        )
        norm_seams = _require_bool(
            normalize_periodic_seams, "BRepHealingPolicy.normalize_periodic_seams"
        )
        orient_gen = _require_bool(
            orient_general_shells, "BRepHealingPolicy.orient_general_shells"
        )
        cap_faces = _require_bool(
            cap_missing_faces, "BRepHealingPolicy.cap_missing_faces"
        )
        max_tol = _require_nonnegative_finite(
            max_healing_tolerance, "BRepHealingPolicy.max_healing_tolerance"
        )
        min_len = _require_nonnegative_finite(
            min_edge_length, "BRepHealingPolicy.min_edge_length"
        )
        moves_geometry = any((rec_pcurves, stitch, collapse, slivers, cap_faces))
        if moves_geometry and max_tol == 0.0:
            raise ValueError(
                "BRepHealingPolicy geometry-moving switches require a strictly positive "
                "max_healing_tolerance."
            )
        if collapse and min_len > max_tol:
            raise ValueError(
                "BRepHealingPolicy.min_edge_length must not exceed max_healing_tolerance "
                f"when collapse_micro_edges is enabled; got min_edge_length={min_len}, "
                f"max_healing_tolerance={max_tol}."
            )
        self.add_missing_seams = add_seams
        self.reverse_inverted_shells = rev_shells
        self.orient_face_senses = orient_faces
        self.recover_general_pcurves = rec_pcurves
        self.stitch_gapped_topology = stitch
        self.collapse_micro_edges = collapse
        self.min_edge_length = min_len
        self.remove_sliver_faces = slivers
        self.normalize_periodic_seams = norm_seams
        self.orient_general_shells = orient_gen
        self.cap_missing_faces = cap_faces
        self.max_healing_tolerance = max_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "brep-healing-policy",
                "add_missing_seams": add_seams,
                "reverse_inverted_shells": rev_shells,
                "orient_face_senses": orient_faces,
                "recover_general_pcurves": rec_pcurves,
                "stitch_gapped_topology": stitch,
                "collapse_micro_edges": collapse,
                "min_edge_length": min_len,
                "remove_sliver_faces": slivers,
                "normalize_periodic_seams": norm_seams,
                "orient_general_shells": orient_gen,
                "cap_missing_faces": cap_faces,
                "max_healing_tolerance": max_tol,
            }
        )

    @classmethod
    def industrial_solid(
        cls,
        *,
        max_healing_tolerance: float = 1.0e-3,
        min_edge_length: float | None = None,
        cap_missing_faces: bool = True,
    ) -> BRepHealingPolicy:
        """Canonical opt-in preset for dirty industrial CAD solid ingestion."""
        tol = _require_nonnegative_finite(
            max_healing_tolerance, "BRepHealingPolicy.max_healing_tolerance"
        )
        if tol <= 0.0:
            raise ValueError(
                "BRepHealingPolicy.industrial_solid requires a positive max_healing_tolerance."
            )
        edge_len = 0.25 * tol if min_edge_length is None else float(min_edge_length)
        return cls(
            add_missing_seams=True,
            reverse_inverted_shells=True,
            orient_face_senses=True,
            recover_general_pcurves=True,
            stitch_gapped_topology=True,
            collapse_micro_edges=edge_len > 0.0,
            min_edge_length=edge_len,
            remove_sliver_faces=True,
            normalize_periodic_seams=True,
            orient_general_shells=True,
            cap_missing_faces=cap_missing_faces,
            max_healing_tolerance=tol,
        )

    @property
    def changes_geometry(self) -> bool:
        return any(
            (
                self.recover_general_pcurves,
                self.stitch_gapped_topology,
                self.collapse_micro_edges,
                self.remove_sliver_faces,
                self.cap_missing_faces,
            )
        )

    @property
    def any_healing_enabled(self) -> bool:
        return any(
            (
                self.add_missing_seams,
                self.reverse_inverted_shells,
                self.orient_face_senses,
                self.recover_general_pcurves,
                self.stitch_gapped_topology,
                self.collapse_micro_edges,
                self.remove_sliver_faces,
                self.normalize_periodic_seams,
                self.orient_general_shells,
                self.cap_missing_faces,
            )
        )

    @property
    def exact_only(self) -> bool:
        """True when only zero-displacement exact repairs are enabled."""
        return not any(
            (
                self.recover_general_pcurves,
                self.stitch_gapped_topology,
                self.collapse_micro_edges,
                self.remove_sliver_faces,
                self.normalize_periodic_seams,
                self.orient_general_shells,
                self.cap_missing_faces,
            )
        )


@final
class BRepHealingDisplacements(StrictModule, NonTrainableState):
    """Certified maximum vertex, edge, face, and overall healing displacements."""

    vertex: float = eqx.field(static=True)
    edge: float = eqx.field(static=True)
    face: float = eqx.field(static=True)
    maximum: float = eqx.field(static=True)

    def __init__(
        self,
        vertex: float = 0.0,
        edge: float = 0.0,
        face: float = 0.0,
    ) -> None:
        v_disp = _require_nonnegative_finite(vertex, "BRepHealingDisplacements.vertex")
        e_disp = _require_nonnegative_finite(edge, "BRepHealingDisplacements.edge")
        f_disp = _require_nonnegative_finite(face, "BRepHealingDisplacements.face")
        self.vertex = v_disp
        self.edge = e_disp
        self.face = f_disp
        self.maximum = max(v_disp, e_disp, f_disp)


@final
class BRepHealingCounts(StrictModule, NonTrainableState):
    """Per-operation counts recorded by a B-Rep healing pass."""

    recovered_pcurves: int = eqx.field(static=True)
    stitched_edges: int = eqx.field(static=True)
    merged_vertices: int = eqx.field(static=True)
    collapsed_micro_edges: int = eqx.field(static=True)
    removed_sliver_faces: int = eqx.field(static=True)
    normalized_seams: int = eqx.field(static=True)
    flipped_shells: int = eqx.field(static=True)
    capped_faces: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        recovered_pcurves: int = 0,
        stitched_edges: int = 0,
        merged_vertices: int = 0,
        collapsed_micro_edges: int = 0,
        removed_sliver_faces: int = 0,
        normalized_seams: int = 0,
        flipped_shells: int = 0,
        capped_faces: int = 0,
    ) -> None:
        self.recovered_pcurves = _require_nonnegative_int(
            recovered_pcurves, "BRepHealingCounts.recovered_pcurves"
        )
        self.stitched_edges = _require_nonnegative_int(
            stitched_edges, "BRepHealingCounts.stitched_edges"
        )
        self.merged_vertices = _require_nonnegative_int(
            merged_vertices, "BRepHealingCounts.merged_vertices"
        )
        self.collapsed_micro_edges = _require_nonnegative_int(
            collapsed_micro_edges, "BRepHealingCounts.collapsed_micro_edges"
        )
        self.removed_sliver_faces = _require_nonnegative_int(
            removed_sliver_faces, "BRepHealingCounts.removed_sliver_faces"
        )
        self.normalized_seams = _require_nonnegative_int(
            normalized_seams, "BRepHealingCounts.normalized_seams"
        )
        self.flipped_shells = _require_nonnegative_int(
            flipped_shells, "BRepHealingCounts.flipped_shells"
        )
        self.capped_faces = _require_nonnegative_int(
            capped_faces, "BRepHealingCounts.capped_faces"
        )

    def as_tuple(self) -> tuple[int, ...]:
        return (
            self.recovered_pcurves,
            self.stitched_edges,
            self.merged_vertices,
            self.collapsed_micro_edges,
            self.removed_sliver_faces,
            self.normalized_seams,
            self.flipped_shells,
            self.capped_faces,
        )

    @property
    def total(self) -> int:
        return sum(self.as_tuple())


@final
class BRepHealingEntityRecord(StrictModule, NonTrainableState):
    """Per-entity ancestry, action, and certified displacement upper bound."""

    source_entity: str = eqx.field(static=True)
    target_entity: str | None = eqx.field(static=True)
    entity_kind: BRepHealingEntityKind = eqx.field(static=True)
    action: BRepHealingAction = eqx.field(static=True)
    displacement_bound: float = eqx.field(static=True)
    detail: str = eqx.field(static=True)

    def __init__(
        self,
        source_entity: str,
        target_entity: str | None,
        entity_kind: BRepHealingEntityKind,
        action: BRepHealingAction,
        displacement_bound: float,
        detail: str = "",
    ) -> None:
        if not isinstance(source_entity, str) or not source_entity:
            raise ValueError("BRepHealingEntityRecord.source_entity must be nonempty.")
        if target_entity is not None and (
            not isinstance(target_entity, str) or not target_entity
        ):
            raise ValueError(
                "BRepHealingEntityRecord.target_entity must be nonempty or None."
            )
        kind_ = parse(
            entity_kind, BRepHealingEntityKind, "BRepHealingEntityRecord.entity_kind"
        )
        action_ = parse(action, BRepHealingAction, "BRepHealingEntityRecord.action")
        bound = _require_nonnegative_finite(
            displacement_bound, "BRepHealingEntityRecord.displacement_bound"
        )
        if not isinstance(detail, str):
            raise TypeError("BRepHealingEntityRecord.detail must be a string.")
        self.source_entity = source_entity
        self.target_entity = target_entity
        self.entity_kind = kind_
        self.action = action_
        self.displacement_bound = bound
        self.detail = detail


@final
class BRepHealingDefect(StrictModule, NonTrainableState):
    """Structured per-entity defect when healing refuses or flags an issue."""

    source_entity: str = eqx.field(static=True)
    defect_kind: BRepHealingDefectKind = eqx.field(static=True)
    measured_violation: float = eqx.field(static=True)
    tolerance_limit: float = eqx.field(static=True)
    message: str = eqx.field(static=True)
    recommended_fallback: str = eqx.field(static=True)

    def __init__(
        self,
        source_entity: str,
        defect_kind: BRepHealingDefectKind,
        measured_violation: float,
        tolerance_limit: float,
        message: str,
        *,
        recommended_fallback: str = _MESH_FALLBACK_GUIDANCE,
    ) -> None:
        if not isinstance(source_entity, str) or not source_entity:
            raise ValueError("BRepHealingDefect.source_entity must be nonempty.")
        kind_ = parse(defect_kind, BRepHealingDefectKind, "BRepHealingDefect.defect_kind")
        if isinstance(measured_violation, (bool, np.bool_)) or not isinstance(
            measured_violation, Real
        ):
            raise TypeError(
                "BRepHealingDefect.measured_violation must be a nonnegative real."
            )
        violation = float(measured_violation)
        if np.isnan(violation) or violation < 0.0:
            raise ValueError(
                "BRepHealingDefect.measured_violation must be nonnegative and non-NaN."
            )
        limit = _require_nonnegative_finite(
            tolerance_limit, "BRepHealingDefect.tolerance_limit"
        )
        if not isinstance(message, str) or not message:
            raise ValueError("BRepHealingDefect.message must be nonempty.")
        if not isinstance(recommended_fallback, str) or not recommended_fallback:
            raise ValueError("BRepHealingDefect.recommended_fallback must be nonempty.")
        self.source_entity = source_entity
        self.defect_kind = kind_
        self.measured_violation = violation
        self.tolerance_limit = limit
        self.message = message
        self.recommended_fallback = recommended_fallback


@final
class BRepHealingEvidence(StrictModule, NonTrainableState):
    """Complete certified audit trail of an opt-in B-Rep healing pass."""

    source_revision: str = eqx.field(static=True)
    healed_revision: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    entity_map: tuple[BRepHealingEntityRecord, ...] = eqx.field(static=True)
    displacements: BRepHealingDisplacements = eqx.field(static=True)
    counts: BRepHealingCounts = eqx.field(static=True)
    defects: tuple[BRepHealingDefect, ...] = eqx.field(static=True)
    changes_interpretation: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        source_revision: str,
        healed_revision: str,
        policy_id: str,
        entity_map: Sequence[BRepHealingEntityRecord],
        displacements: BRepHealingDisplacements = BRepHealingDisplacements(),
        counts: BRepHealingCounts = BRepHealingCounts(),
        defects: Sequence[BRepHealingDefect] = (),
        changes_interpretation: bool = False,
    ) -> None:
        if not isinstance(source_revision, str) or not source_revision:
            raise ValueError("BRepHealingEvidence.source_revision must be nonempty.")
        if not isinstance(healed_revision, str) or not healed_revision:
            raise ValueError("BRepHealingEvidence.healed_revision must be nonempty.")
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("BRepHealingEvidence.policy_id must be nonempty.")
        records = tuple(entity_map)
        if any(not isinstance(item, BRepHealingEntityRecord) for item in records):
            raise TypeError(
                "BRepHealingEvidence.entity_map must contain BRepHealingEntityRecord items."
            )
        defect_rows = tuple(defects)
        if any(not isinstance(item, BRepHealingDefect) for item in defect_rows):
            raise TypeError(
                "BRepHealingEvidence.defects must contain BRepHealingDefect items."
            )
        changes = _require_bool(
            changes_interpretation, "BRepHealingEvidence.changes_interpretation"
        )
        self.source_revision = source_revision
        self.healed_revision = healed_revision
        self.policy_id = policy_id
        self.entity_map = records
        self.displacements = displacements
        self.counts = counts
        self.defects = defect_rows
        self.changes_interpretation = changes
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "brep-healing-evidence",
                "source_revision": source_revision,
                "healed_revision": healed_revision,
                "policy_id": policy_id,
                "max_vertex_displacement": float(displacements.vertex).hex(),
                "max_edge_displacement": float(displacements.edge).hex(),
                "max_face_displacement": float(displacements.face).hex(),
                "max_displacement": float(displacements.maximum).hex(),
                "counts": list(counts.as_tuple()),
                "changes_interpretation": changes,
                "entity_map": [
                    [
                        row.source_entity,
                        row.target_entity,
                        row.entity_kind,
                        row.action,
                        float(row.displacement_bound).hex(),
                    ]
                    for row in records
                ],
                "defects": [
                    [
                        item.source_entity,
                        item.defect_kind,
                        float(item.measured_violation).hex()
                        if isfinite(item.measured_violation)
                        else "inf",
                        float(item.tolerance_limit).hex(),
                    ]
                    for item in defect_rows
                ],
            }
        )


class BRepHealingFailure(CadInterchangeError):
    """Fail-closed B-Rep healing refusal carrying offending entities and fallback."""

    defects: tuple[BRepHealingDefect, ...]
    mesh_fallback_hint: str
    stage: CadStage | None

    def __init__(
        self,
        message: str,
        /,
        *,
        defects: Sequence[BRepHealingDefect] = (),
        entity: str = "DATA",
        chain: Sequence[str] = (),
        mesh_fallback_hint: str = _MESH_FALLBACK_GUIDANCE,
        stage: CadStage | None = None,
    ) -> None:
        defect_tuple = tuple(defects)
        if any(not isinstance(item, BRepHealingDefect) for item in defect_tuple):
            raise TypeError(
                "BRepHealingFailure.defects must contain BRepHealingDefect values."
            )
        if not isinstance(mesh_fallback_hint, str) or not mesh_fallback_hint:
            raise ValueError("BRepHealingFailure.mesh_fallback_hint must be nonempty.")
        self.defects = defect_tuple
        self.mesh_fallback_hint = mesh_fallback_hint
        self.stage = stage
        summary_entities = ", ".join(
            dict.fromkeys(item.source_entity for item in defect_tuple[:8])
        )
        detail = message
        if summary_entities:
            detail = f"{detail} Offending entities: {summary_entities}."
        detail = f"{detail} Fallback: {mesh_fallback_hint}"
        super().__init__(
            CadRefusal("inconsistent-geometry", entity, tuple(chain), detail)
        )


@final
class CertifiedPCurveRecovery(StrictModule, NonTrainableState):
    """Interval-certified 2D B-spline p-curve recovered by native meshcore."""

    pcurve: BSplineCurve
    certified_max_gap: float = eqx.field(static=True)
    crosses_seam: bool = eqx.field(static=True)
    touches_pole: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        pcurve: BSplineCurve,
        certified_max_gap: float,
        *,
        crosses_seam: bool = False,
        touches_pole: bool = False,
    ) -> None:
        if pcurve.ambient_dimension != 2:
            raise TypeError("CertifiedPCurveRecovery.pcurve must be a 2D BSplineCurve.")
        gap = _require_nonnegative_finite(
            certified_max_gap, "CertifiedPCurveRecovery.certified_max_gap"
        )
        self.pcurve = pcurve
        self.certified_max_gap = gap
        self.crosses_seam = _require_bool(
            crosses_seam, "CertifiedPCurveRecovery.crosses_seam"
        )
        self.touches_pole = _require_bool(
            touches_pole, "CertifiedPCurveRecovery.touches_pole"
        )


@final
class UnhealedBRepMeshHandoff(StrictModule, NonTrainableState):
    """Triangle soup and repair recommendation extracted from an unhealed B-Rep."""

    vertices: np.ndarray
    triangles: np.ndarray
    tolerance: float = eqx.field(static=True)
    source_face_labels: tuple[str, ...] = eqx.field(static=True)
    triangle_face_indices: np.ndarray
    recommended_repair_policy: SurfaceRepairPolicy = eqx.field(static=True)
    fallback_guidance: str = eqx.field(static=True)
    handoff_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        vertices: np.ndarray,
        triangles: np.ndarray,
        tolerance: float,
        source_face_labels: Sequence[str],
        triangle_face_indices: np.ndarray,
        recommended_repair_policy: SurfaceRepairPolicy,
        fallback_guidance: str = _MESH_FALLBACK_GUIDANCE,
    ) -> None:
        pts = np.ascontiguousarray(vertices, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int32)
        face_ids = np.ascontiguousarray(triangle_face_indices, dtype=np.int32)
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
            raise ValueError("UnhealedBRepMeshHandoff.vertices must be finite (V, 3).")
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError("UnhealedBRepMeshHandoff.triangles must have shape (T, 3).")
        if face_ids.ndim != 1 or face_ids.shape[0] != tris.shape[0]:
            raise ValueError(
                "UnhealedBRepMeshHandoff.triangle_face_indices must align with triangles."
            )
        tol = _require_nonnegative_finite(tolerance, "UnhealedBRepMeshHandoff.tolerance")
        labels = tuple(str(label) for label in source_face_labels)
        pts.setflags(write=False)
        tris.setflags(write=False)
        face_ids.setflags(write=False)
        self.vertices = pts
        self.triangles = tris
        self.tolerance = tol
        self.source_face_labels = labels
        self.triangle_face_indices = face_ids
        self.recommended_repair_policy = recommended_repair_policy
        self.fallback_guidance = fallback_guidance
        self.handoff_id = canonical_fingerprint(
            {
                "kind": "unhealed-brep-mesh-handoff",
                "vertex_count": pts.shape[0],
                "triangle_count": tris.shape[0],
                "tolerance": float(tol).hex(),
                "policy": recommended_repair_policy.policy_id,
                "faces": list(labels),
            }
        )


# -------------------------------------------- Exact Geometry-Preserving Repairs


def repair_record(entity: str, reason: str, /) -> AdapterLoss:
    """Retain the source entity and the proof authorizing its repair."""
    return AdapterLoss(
        f"geometry.step-repairs.{entity}",
        "import",
        "transformed",
        reason,
        changes_interpretation=False,
    )


@checked
def supporting_plane_sense(
    patch: PlanePatch,
    points: tuple[np.ndarray, ...],
    label: str,
    /,
) -> int:
    """Prove outward coorientation of a convex linear shell, using rational dots."""
    sides = _plane_sides(patch, points)
    if sides and all(value <= 0 for value in sides) and any(value < 0 for value in sides):
        return 1
    if sides and all(value >= 0 for value in sides) and any(value > 0 for value in sides):
        return -1
    raise refuse(
        "unsupported-entity",
        label,
        "Face-sense repair requires a strict rational supporting plane of a convex linear shell; "
        "nonconvex, degenerate, curved, or unresolved outward tests refuse.",
    )


def _plane_sides(
    patch: PlanePatch, points: tuple[np.ndarray, ...], /
) -> tuple[Fraction, ...]:
    first = tuple(Fraction(float(value)) for value in np.asarray(patch.first_axis))
    second = tuple(Fraction(float(value)) for value in np.asarray(patch.second_axis))
    origin = tuple(Fraction(float(value)) for value in np.asarray(patch.origin))
    normal = tuple(
        first[(axis + 1) % 3] * second[(axis + 2) % 3]
        - first[(axis + 2) % 3] * second[(axis + 1) % 3]
        for axis in range(3)
    )
    return tuple(
        sum(
            (
                (Fraction(float(point[axis])) - origin[axis]) * normal[axis]
                for axis in range(3)
            ),
            Fraction(0),
        )
        for point in points
    )


def _assemble(
    model: BRepModel,
    geometry: BRepGeometry,
    /,
    *,
    tessellation: BRepTessellationPolicy | None = None,
) -> BRepModel:
    return assemble_brep_model(
        geometry,
        model.patches,
        model.parameter_bounds,
        model.orientation,
        model.physical_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=model.report.source_id,
        source_format=model.report.source_format,
        source_digest=model.report.source_digest,
        import_policy_id=model.report.import_policy_id,
        converted_surface_count=model.report.converted_surface_count,
        curve_surface_tolerance=model.report.curve_surface_tolerance,
        curve_surface_scale=model.report.curve_surface_scale,
        tessellation=tessellation,
        trim_domains=model.trim_domains,
    )


def _shell_polyhedron(
    model: BRepModel, geometry: BRepGeometry, shell: int, /
) -> _ConvexShell:
    vertex_ids = tuple(
        sorted(
            {
                vertex
                for face in geometry.shell_faces[shell]
                for loop in geometry.face_loops[face]
                for coedge in loop
                for vertex in geometry.edge_vertices[geometry.coedge_edges[coedge]]
            }
        )
    )
    if not vertex_ids:
        raise ValueError(f"Shell {shell} has no source vertices.")
    exact_points = geometry.vertex_exact_points
    points_list: list[_Point3] = []
    for vertex in vertex_ids:
        exact_point = exact_points[vertex]
        if exact_point is not None:
            points_list.append((exact_point[0], exact_point[1], exact_point[2]))
        else:
            point = np.asarray(geometry.vertex_points[vertex])
            points_list.append(
                (
                    Fraction.from_float(float(point[0])),
                    Fraction.from_float(float(point[1])),
                    Fraction.from_float(float(point[2])),
                )
            )
    points: tuple[_Point3, ...] = tuple(points_list)
    point_by_vertex = dict(zip(vertex_ids, points, strict=True))
    planes: list[_Plane] = []
    edge_ids: set[tuple[int, int]] = set()

    def vector(first: _Point3, second: _Point3, /) -> _Point3:
        return (
            second[0] - first[0],
            second[1] - first[1],
            second[2] - first[2],
        )

    def cross(first: _Point3, second: _Point3, /) -> _Point3:
        return (
            first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0],
        )

    def dot(first: _Point3, second: _Point3, /) -> Fraction:
        return sum((first[axis] * second[axis] for axis in range(3)), Fraction(0))

    for face in geometry.shell_faces[shell]:
        patch = model.patches[face]
        if not isinstance(patch, PlanePatch):
            raise ValueError(
                f"Convex STEP shell repair requires plane faces; got face {face}."
            )
        loops = geometry.face_loops[face]
        if len(loops) != 1 or len(loops[0]) < 3:
            raise ValueError(
                f"Convex STEP shell repair requires one simple face loop; got face {face}."
            )
        polygon: list[int] = []
        for coedge in loops[0]:
            edge = geometry.coedge_edges[coedge]
            curve_index = geometry.edge_curves[edge]
            if curve_index < 0 or not isinstance(geometry.curves[curve_index], LineCurve):
                raise ValueError(
                    f"Convex STEP shell repair requires linear edges; got edge {edge}."
                )
            first_vertex, second_vertex = geometry.edge_vertices[edge]
            start = first_vertex if geometry.coedge_senses[coedge] > 0 else second_vertex
            polygon.append(start)
            edge_ids.add(
                (min(first_vertex, second_vertex), max(first_vertex, second_vertex))
            )
        origin_values = np.asarray(patch.origin)
        origin: _Point3 = (
            Fraction.from_float(float(origin_values[0])),
            Fraction.from_float(float(origin_values[1])),
            Fraction.from_float(float(origin_values[2])),
        )
        first_axis_values = np.asarray(patch.first_axis)
        first_axis: _Point3 = (
            Fraction.from_float(float(first_axis_values[0])),
            Fraction.from_float(float(first_axis_values[1])),
            Fraction.from_float(float(first_axis_values[2])),
        )
        second_axis_values = np.asarray(patch.second_axis)
        second_axis: _Point3 = (
            Fraction.from_float(float(second_axis_values[0])),
            Fraction.from_float(float(second_axis_values[1])),
            Fraction.from_float(float(second_axis_values[2])),
        )
        normal = cross(first_axis, second_axis)
        if not any(normal):
            raise ValueError(f"Plane face {face} has a degenerate normal.")
        face_points = tuple(point_by_vertex[vertex] for vertex in polygon)
        if any(dot(vector(origin, point), normal) != 0 for point in face_points):
            raise ValueError(
                f"Plane face {face} does not contain its exact source loop vertices."
            )
        turns = []
        for index in range(len(face_points)):
            first = vector(
                face_points[index], face_points[(index + 1) % len(face_points)]
            )
            second = vector(
                face_points[(index + 1) % len(face_points)],
                face_points[(index + 2) % len(face_points)],
            )
            turn = dot(cross(first, second), normal)
            if turn:
                turns.append(1 if turn > 0 else -1)
        if not turns or len(set(turns)) != 1:
            raise ValueError(f"Plane face {face} is not a convex nondegenerate polygon.")
        sides = {
            1 if side > 0 else -1
            for point in points
            if (side := dot(vector(origin, point), normal)) != 0
        }
        if len(sides) != 1:
            raise ValueError(
                f"Plane face {face} is not a strict convex-shell supporting plane."
            )
        planes.append((origin, normal, next(iter(sides))))
    edges = tuple(
        (point_by_vertex[first], point_by_vertex[second])
        for first, second in sorted(edge_ids)
    )
    return points, tuple(planes), edges


def _strictly_inside(points: tuple[_Point3, ...], planes: tuple[_Plane, ...], /) -> bool:
    for origin, normal, interior_sign in planes:
        for point in points:
            side = sum(
                ((point[axis] - origin[axis]) * normal[axis] for axis in range(3)),
                Fraction(0),
            )
            if side == 0 or (1 if side > 0 else -1) != interior_sign:
                return False
    return True


def _shells_separated(first: _ConvexShell, second: _ConvexShell, /) -> bool:
    first_points, first_planes, first_edges = first
    second_points, second_planes, second_edges = second
    axes = [plane[1] for plane in (*first_planes, *second_planes)]
    for first_edge in first_edges:
        first_direction = tuple(
            first_edge[1][axis] - first_edge[0][axis] for axis in range(3)
        )
        for second_edge in second_edges:
            second_direction = tuple(
                second_edge[1][axis] - second_edge[0][axis] for axis in range(3)
            )
            axis = (
                first_direction[1] * second_direction[2]
                - first_direction[2] * second_direction[1],
                first_direction[2] * second_direction[0]
                - first_direction[0] * second_direction[2],
                first_direction[0] * second_direction[1]
                - first_direction[1] * second_direction[0],
            )
            if any(axis):
                axes.append(axis)
    for axis in axes:
        first_projection = tuple(
            sum((point[index] * axis[index] for index in range(3)), Fraction(0))
            for point in first_points
        )
        second_projection = tuple(
            sum((point[index] * axis[index] for index in range(3)), Fraction(0))
            for point in second_points
        )
        if max(first_projection) < min(second_projection) or max(second_projection) < min(
            first_projection
        ):
            return True
    return False


def _shell_nesting_depth(
    model: BRepModel,
    geometry: BRepGeometry,
    shell: int,
    shells: tuple[int, ...],
    /,
) -> int:
    polyhedra = {item: _shell_polyhedron(model, geometry, item) for item in shells}
    source_points = polyhedra[shell][0]
    depth = 0
    for other in shells:
        if other == shell:
            continue
        other_points, other_planes, _ = polyhedra[other]
        source_inside = _strictly_inside(source_points, other_planes)
        other_inside = _strictly_inside(other_points, polyhedra[shell][1])
        if source_inside and other_inside:
            raise ValueError("Two source shells have identical strict containment.")
        if source_inside:
            depth += 1
        elif not other_inside and not _shells_separated(
            polyhedra[shell], polyhedra[other]
        ):
            raise ValueError(
                f"Shells {shell} and {other} overlap or touch without strict nesting."
            )
    return depth


def _shell_reversal_record(
    policy: BRepHealingPolicy, label: str, volume_sign: int, depth: int, /
) -> AdapterLoss | None:
    if volume_sign not in (-1, 1):
        raise ValueError(f"Shell {label} has no certified nonzero volume sign.")
    expected_positive = depth % 2 == 0
    if (volume_sign > 0) == expected_positive:
        return None
    if not policy.reverse_inverted_shells:
        raise refuse(
            "inverted-shell",
            label,
            f"Certified signed volume sign {volume_sign} disagrees with "
            f"nesting depth {depth} ({'outer' if expected_positive else 'cavity'}); "
            "enable BRepHealingPolicy(reverse_inverted_shells=True).",
        )
    return repair_record(
        label,
        f"Reversed shell: certified signed volume sign {volume_sign} "
        f"has the wrong sign at certified nesting depth {depth}; carriers and tolerance unchanged.",
    )


@checked
def repair_shells(
    model: BRepModel,
    policy: BRepHealingPolicy,
    labels: tuple[str, ...],
    /,
) -> tuple[BRepModel, tuple[AdapterLoss, ...]]:
    """Reverse only shells whose certified sign disagrees with strict nesting."""
    geometry = model.geometry
    if not geometry.solid_shells:
        return model, ()
    volume_signs = tuple(
        brep_shell_volume_sign(model, shell) for shell in range(len(geometry.shell_faces))
    )
    signs = list(geometry.shell_orientations)
    repairs: list[AdapterLoss] = []
    for shells in geometry.solid_shells:
        shell_group = tuple(shells)
        for shell in shell_group:
            depth = _shell_nesting_depth(model, geometry, shell, shell_group)
            record = _shell_reversal_record(
                policy, labels[shell], volume_signs[shell], depth
            )
            if record is not None:
                signs[shell] = tuple(-sign for sign in signs[shell])
                repairs.append(record)
    if not repairs:
        return model, ()
    tessellation = None
    if model.tessellation is not None:
        tessellation = BRepTessellationPolicy(
            linear_deflection=model.tessellation.linear_deflection,
            angular_deflection=model.tessellation.angular_deflection,
        )
    return (
        _assemble(
            model,
            replace(geometry, shell_orientations=tuple(signs)),
            tessellation=tessellation,
        ),
        tuple(repairs),
    )


@checked
def audit_shells(
    model: BRepModel,
    policy: BRepHealingPolicy,
    labels: tuple[str, ...],
    /,
) -> tuple[BRepModel, tuple[AdapterLoss, ...], tuple[str, ...]]:
    """Audit source shell signs; unresolved unsupported evidence stays explicit."""
    try:
        repaired, records = repair_shells(model, policy, labels)
        return repaired, records, ()
    except CadInterchangeError as error:
        if error.refusal.reason == "inverted-shell" or policy.reverse_inverted_shells:
            raise
        reason = str(error)
    except (NotImplementedError, ValueError) as error:
        if policy.reverse_inverted_shells:
            raise refuse("unsupported-entity", "shells", str(error)) from error
        reason = str(error)
    return (
        model,
        (),
        tuple(f"orientation_unresolved {label}: {reason}" for label in labels),
    )


def _cylinder_ring(
    stage: CadStage,
    patch: CylinderPatch,
    edge: int,
    label: str,
    axis: tuple[Fraction, ...],
    origin: tuple[Fraction, ...],
    component: int,
    /,
) -> tuple[float, int, int]:
    """Prove one full cylinder boundary circle and its authored seam endpoint."""
    curve = stage.curves[stage.edge_curves[edge]]
    if (
        not isinstance(curve, CircleCurve)
        or stage.edge_ranges[edge] != (0.0, 2 * np.pi)
        or stage.edge_vertices[edge][0] != stage.edge_vertices[edge][1]
        or not np.array_equal(curve.first_axis, patch.first_axis)
        or not np.array_equal(curve.second_axis, patch.second_axis)
        or float(curve.radius) != float(patch.radius)
    ):
        raise refuse(
            "unsupported-entity",
            label,
            "Cylinder seam bounds must share the native circle frame and radius.",
        )
    center = tuple(Fraction(float(x)) for x in np.asarray(curve.center))
    height = (center[component] - origin[component]) / axis[component]
    vertex = stage.edge_vertices[edge][0]
    expected = tuple(
        center[i] + Fraction(float(patch.radius)) * Fraction(float(patch.first_axis[i]))
        for i in range(3)
    )
    if (
        any(center[i] != origin[i] + height * axis[i] for i in range(3))
        or Fraction(float(height)) != height
        or any(
            Fraction(float(stage.vertices[vertex][i])) != expected[i] for i in range(3)
        )
    ):
        raise refuse(
            "unsupported-entity",
            label,
            "Cylinder seam endpoints lack rational axial incidence; geometry-moving repair refuses.",
        )
    return float(height), edge, vertex


@checked
def add_cylinder_seam(
    stage: CadStage,
    patch: CylinderPatch,
    loops: list[list[StagedCoedge]],
    label: str,
    /,
) -> list[StagedCoedge]:
    """Join two authored full axial circle bounds with one longitudinal seam."""
    if len(loops) != 2 or any(len(loop) != 1 for loop in loops):
        raise refuse(
            "unsupported-entity",
            label,
            "Cylinder seam repair requires exactly two full circle bounds.",
        )
    rings: list[tuple[float, int, int]] = []
    axis = tuple(Fraction(float(x)) for x in np.asarray(patch.axis))
    origin = tuple(Fraction(float(x)) for x in np.asarray(patch.origin))
    component = next((i for i, value in enumerate(axis) if value), None)
    if component is None:
        raise refuse("unsupported-entity", label, "Cylinder axis is degenerate.")
    for loop in loops:
        rings.append(
            _cylinder_ring(stage, patch, loop[0].edge, label, axis, origin, component)
        )
    rings.sort()
    (lower, bottom, start), (upper, top, end) = rings
    if not lower < upper:
        raise refuse(
            "unsupported-entity", label, "Cylinder seam requires distinct axial bounds."
        )
    seam_curve = SurfaceIsoparametricCurve(patch, 0, 0.0, parameter_range=(lower, upper))
    seam = stage.edge(seam_curve, start, end, label, parameter_range=(lower, upper))
    source = LineCurve((0.0, 0.0), (0.0, 1.0))
    for edge in (bottom, top):
        stage.native_phase(edge, patch, 0)
    return [
        StagedCoedge(
            bottom, 1, LineCurve((0.0, lower), (1.0, 0.0)), label, origin="absent"
        ),
        StagedCoedge(
            seam, 1, PeriodicPCurve(source, patch, (1, 0)), label, origin="absent"
        ),
        StagedCoedge(
            top, -1, LineCurve((0.0, upper), (1.0, 0.0)), label, origin="absent"
        ),
        StagedCoedge(
            seam, -1, PeriodicPCurve(source, patch, (0, 0)), label, origin="absent"
        ),
    ]
