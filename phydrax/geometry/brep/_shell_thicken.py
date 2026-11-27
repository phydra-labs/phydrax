#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified 3D B-Rep shelling and open-sheet thickening operations."""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import asin, atan2, comb, cos, isfinite, isqrt, pi, sin, sqrt, tan
from numbers import Real
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._interpolation import RationalBSplineSurfaceSpan
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...linalg._exact import determinant_exact
from ...typing import checked, parse
from .._cad_revision import (
    AssociationCoverageEvidence,
    AssociationGraph,
    CADRevision,
    OccurrenceCorrespondence,
    OccurrenceCorrespondenceTransaction,
)
from .._rational import (
    binary64_norm,
    fraction_down,
    fraction_up,
    rational_cross,
    rational_vector,
)
from ._assembly import BRepAffinePlacement, BRepAssemblyGraph
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._conic_gaps import endpoint_gap_bounds
from ._constructors import (
    _axial_plane,
    _Builder,
    assemble_brep_model,
    brep_extrusion,
    brep_revolution,
    brep_sphere,
    brep_torus,
    BRepTessellationPolicy,
    PlanarProfile,
    ProfileArc,
    ProfileCurveUse,
    ProfileLine,
    ProfileLoop,
    ProfilePlane,
    ProfileSegment,
)
from ._edge_classification import brep_edge_classification
from ._loft_sweep import (
    certify_bspline_patches_embedding,
    certify_surface_regularity,
)
from ._model import BRepEntityId, BRepGeometry, BRepModel
from ._offset_rounding import publish_endpoint_rounding, rounding_norm
from ._partition import _entity_text, cad_revision_from_brep_model
from ._patches import (
    AbstractCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
    RevolutionQuadricWitness,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._planar_arrangement import inside_loop, on_segment
from ._planar_offset import _dot, _dot3, _normal, _solve, _sub, planar_carrier


ShellCornerMode: TypeAlias = Literal["intersection", "round"]
ShellDirection: TypeAlias = Literal["inward", "outward", "symmetric"]
ShellThickenStatus: TypeAlias = Literal["certified", "unsupported", "unresolved"]

type _ExactVec = tuple[Fraction, ...]
type _ExactVec3 = tuple[Fraction, Fraction, Fraction]
type _Plane = tuple[_ExactVec, Fraction]
type _Box = tuple[tuple[Fraction, Fraction], ...]
type _IntervalScalar = tuple[float, float]
type _IntervalVec3 = tuple[np.ndarray, np.ndarray]

_ZERO = Fraction(0)
_ONE = Fraction(1)
_TWO_PI = 2.0 * pi
_EXACT_SHELL_POLICY_ID = canonical_fingerprint({"kind": "exact-native-shell"})
_EXACT_THICKEN_POLICY_ID = canonical_fingerprint({"kind": "exact-native-thicken"})


# ---------------------------------------------------------------------------
# Public result contracts


def _validate_finite_real(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    scalar = float(value)
    if not isfinite(scalar):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return scalar


@final
class BRepShellResult(StrictModule):
    """Result contract for native 3D B-Rep shelling."""

    status: ShellThickenStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    source_model_id: str = eqx.field(static=True)
    removed_faces: tuple[BRepEntityId, ...] = eqx.field(static=True)
    thickness: float = eqx.field(static=True)
    corner_mode: ShellCornerMode = eqx.field(static=True)
    model: BRepModel | None
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    association_graph: AssociationGraph | None = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: ShellThickenStatus,
        reason: str,
        source_model_id: str,
        removed_faces: Sequence[BRepEntityId] = (),
        thickness: float,
        corner_mode: ShellCornerMode = "intersection",
        model: BRepModel | None = None,
        evidence: CertifiedApproximationEvidence | None = None,
        association_graph: AssociationGraph | None = None,
    ) -> None:
        parsed_status = parse(status, ShellThickenStatus, "shell.status")
        parsed_corner = parse(corner_mode, ShellCornerMode, "shell.corner_mode")
        if not isinstance(reason, str):
            raise TypeError("shell.reason must be a string.")
        if not isinstance(source_model_id, str) or not source_model_id:
            raise ValueError("shell.source_model_id must be a non-empty string.")
        removed = tuple(removed_faces)
        if any(not isinstance(item, BRepEntityId) for item in removed):
            raise TypeError("shell.removed_faces must contain only BRepEntityId values.")
        thickness_ = _validate_finite_real(thickness, "shell.thickness")
        if model is not None and not isinstance(model, BRepModel):
            raise TypeError("shell.model must be a BRepModel or None.")
        if (parsed_status == "certified") != (model is not None):
            raise ValueError(
                "BRepShellResult.model must be present if and only if status is 'certified'."
            )
        if parsed_status == "certified" and not (thickness_ > 0.0):
            raise ValueError("Certified BRepShellResult requires positive thickness.")
        if evidence is not None and not isinstance(
            evidence, CertifiedApproximationEvidence
        ):
            raise TypeError(
                "shell.evidence must be a CertifiedApproximationEvidence or None."
            )
        if association_graph is not None and not isinstance(
            association_graph, AssociationGraph
        ):
            raise TypeError(
                "shell.association_graph must be an AssociationGraph or None."
            )
        self.status = parsed_status
        self.reason = reason
        self.source_model_id = source_model_id
        self.removed_faces = removed
        self.thickness = thickness_
        self.corner_mode = parsed_corner
        self.model = model
        self.evidence = evidence
        self.association_graph = association_graph
        self.result_id = canonical_fingerprint(
            {
                "kind": "brep-shell-result",
                "status": parsed_status,
                "reason": reason,
                "source_model_id": source_model_id,
                "removed_faces": tuple(_entity_text(item) for item in removed),
                "thickness": thickness_,
                "corner_mode": parsed_corner,
                "model_id": None if model is None else model.model_id,
                "evidence_id": None if evidence is None else evidence.evidence_id,
                "association_graph_id": (
                    None if association_graph is None else association_graph.graph_id
                ),
            }
        )


@final
class BRepThickenResult(StrictModule):
    """Result contract for native 3D B-Rep open-sheet thickening."""

    status: ShellThickenStatus = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    source_model_id: str = eqx.field(static=True)
    thickness: float = eqx.field(static=True)
    direction: ShellDirection = eqx.field(static=True)
    model: BRepModel | None
    evidence: CertifiedApproximationEvidence | None = eqx.field(static=True)
    association_graph: AssociationGraph | None = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: ShellThickenStatus,
        reason: str,
        source_model_id: str,
        thickness: float,
        direction: ShellDirection = "outward",
        model: BRepModel | None = None,
        evidence: CertifiedApproximationEvidence | None = None,
        association_graph: AssociationGraph | None = None,
    ) -> None:
        parsed_status = parse(status, ShellThickenStatus, "thicken.status")
        parsed_direction = parse(direction, ShellDirection, "thicken.direction")
        if not isinstance(reason, str):
            raise TypeError("thicken.reason must be a string.")
        if not isinstance(source_model_id, str) or not source_model_id:
            raise ValueError("thicken.source_model_id must be a non-empty string.")
        thickness_ = _validate_finite_real(thickness, "thicken.thickness")
        if model is not None and not isinstance(model, BRepModel):
            raise TypeError("thicken.model must be a BRepModel or None.")
        if (parsed_status == "certified") != (model is not None):
            raise ValueError(
                "BRepThickenResult.model must be present if and only if status is 'certified'."
            )
        if parsed_status == "certified" and not (thickness_ > 0.0):
            raise ValueError("Certified BRepThickenResult requires positive thickness.")
        if evidence is not None and not isinstance(
            evidence, CertifiedApproximationEvidence
        ):
            raise TypeError(
                "thicken.evidence must be a CertifiedApproximationEvidence or None."
            )
        if association_graph is not None and not isinstance(
            association_graph, AssociationGraph
        ):
            raise TypeError(
                "thicken.association_graph must be an AssociationGraph or None."
            )
        self.status = parsed_status
        self.reason = reason
        self.source_model_id = source_model_id
        self.thickness = thickness_
        self.direction = parsed_direction
        self.model = model
        self.evidence = evidence
        self.association_graph = association_graph
        self.result_id = canonical_fingerprint(
            {
                "kind": "brep-thicken-result",
                "status": parsed_status,
                "reason": reason,
                "source_model_id": source_model_id,
                "thickness": thickness_,
                "direction": parsed_direction,
                "model_id": None if model is None else model.model_id,
                "evidence_id": None if evidence is None else evidence.evidence_id,
                "association_graph_id": (
                    None if association_graph is None else association_graph.graph_id
                ),
            }
        )


def _shell_refusal(
    model: BRepModel,
    removed: tuple[BRepEntityId, ...],
    thickness: float,
    corner_mode: ShellCornerMode,
    status: ShellThickenStatus,
    reason: str,
    /,
    *,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepShellResult:
    return BRepShellResult(
        status=status,
        reason=reason,
        source_model_id=model.source_revision,
        removed_faces=removed,
        thickness=thickness,
        corner_mode=corner_mode,
        model=None,
        evidence=evidence,
        association_graph=None,
    )


def _thicken_refusal(
    sheet: BRepModel,
    thickness: float,
    direction: ShellDirection,
    status: ShellThickenStatus,
    reason: str,
    /,
    *,
    evidence: CertifiedApproximationEvidence | None = None,
) -> BRepThickenResult:
    return BRepThickenResult(
        status=status,
        reason=reason,
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=None,
        evidence=evidence,
        association_graph=None,
    )


# ---------------------------------------------------------------------------
# Lineage & shared geometry utilities


def _signed_offset_bounds(
    thickness: float, direction: ShellDirection, /
) -> tuple[float, float]:
    """Return signed (lower, upper) offset distances along the outward normal."""
    match direction:
        case "inward":
            return -thickness, 0.0
        case "outward":
            return 0.0, thickness
        case "symmetric":
            half = 0.5 * thickness
            return -half, half
        case _:
            assert_never(direction)


def _placement_is_exact_isometry(placement: BRepAffinePlacement, /) -> bool:
    """Return True iff the linear part L of placement satisfies L^T L == I_3 exactly."""
    m = placement.matrix
    for i in range(3):
        for j in range(3):
            dot = sum((m[k][i] * m[k][j] for k in range(3)), _ZERO)
            expected = _ONE if i == j else _ZERO
            if dot != expected:
                return False
    return True


def _assembly_is_default_identity(assembly: BRepAssemblyGraph, /) -> bool:
    return (
        assembly.solid_count == 1
        and len(assembly.roots) == 1
        and not assembly.definitions
        and assembly.roots[0].solid_index == 0
        and assembly.roots[0].placement == BRepAffinePlacement.identity()
        and not assembly.occurrence_evidence
    )


def _verify_shell_assembly_and_shells(model: BRepModel, /) -> str | None:
    if len(model.geometry.solid_shells) != 1 or len(model.geometry.solid_shells[0]) != 1:
        return (
            "brep_shell requires a single-shell solid (re-shelling a multi-shell hollow "
            "solid is not supported)."
        )
    for occ in model.geometry.iter_occurrences():
        if not _placement_is_exact_isometry(occ.placement):
            return (
                f"brep_shell requires rigid isometric occurrence placements; occurrence "
                f"{occ.path!r} applies non-isometric scaling or shear."
            )
    return None


def _attach_assembly_graph(
    published: BRepModel,
    assembly: BRepAssemblyGraph,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepModel | None:
    """Attach source assembly_graph onto a shelled BRepModel preserving placements & multiplicity."""
    if (
        _assembly_is_default_identity(assembly)
        or published.geometry.assembly_graph == assembly
    ):
        return published
    if published.topology.num_solids != assembly.solid_count:
        return None
    g = published.geometry
    new_geom = BRepGeometry(
        vertex_points=np.asarray(g.vertex_points, dtype=np.float64),
        vertex_exact_points=g.vertex_exact_points,
        vertex_roots=g.vertex_roots,
        edge_endpoint_roots=g.edge_endpoint_roots,
        coedge_endpoint_roots=g.coedge_endpoint_roots,
        edge_vertex_gap_bounds=g.edge_vertex_gap_bounds,
        edge_face_gap_bounds=g.edge_face_gap_bounds,
        curves=g.curves,
        edge_curves=g.edge_curves,
        edge_ranges=np.asarray(g.edge_ranges, dtype=np.float64),
        edge_vertices=g.edge_vertices,
        pcurves=g.pcurves,
        coedge_edges=g.coedge_edges,
        coedge_senses=g.coedge_senses,
        face_loops=g.face_loops,
        shell_faces=g.shell_faces,
        shell_orientations=g.shell_orientations,
        solid_shells=g.solid_shells,
        assembly_graph=assembly,
    )
    return assemble_brep_model(
        new_geom,
        published.patches,
        np.asarray(published.parameter_bounds, dtype=np.float64),
        np.asarray(published.orientation, dtype=np.float64),
        published.physical_tags,
        coordinate_contract=published.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=published.trim_domains,
    )


def _qualified_occurrence_lookup(
    model: BRepModel, rev: CADRevision, /
) -> tuple[
    dict[tuple[str, int, tuple[str, ...]], str],
    dict[tuple[str, ...], str],
]:
    """Index revision occurrence_ids by exact (kind, index, path) and assembly namespace."""
    by_kind_text: dict[tuple[str, str], str] = {
        (occ.kind, occ.entity_id): occ.occurrence_id for occ in rev.occurrences
    }
    entity_lookup: dict[tuple[str, int, tuple[str, ...]], str] = {}
    records = model.geometry.qualified_entity_incidence(
        model.source_id, model.source_revision
    )
    for rec in records:
        ent = rec.member
        occ_id = by_kind_text.get((ent.kind, _entity_text(ent)))
        if occ_id is not None:
            entity_lookup[(ent.kind, ent.index, ent.occurrence_path)] = occ_id
    namespaces = (
        {rec.member.occurrence_path for rec in records if rec.member.occurrence_path}
        | {c.path for c in model.geometry.iter_assembly_containers()}
        | {o.path for o in model.geometry.iter_occurrences()}
    )
    ns_lookup: dict[tuple[str, ...], str] = {}
    for ns in namespaces:
        ns_id = canonical_fingerprint(
            {
                "kind": "cad-instance-namespace",
                "source_id": model.source_id,
                "source_revision": model.source_revision,
                "path": ns,
            }
        )
        occ_id = by_kind_text.get(("assembly", ns_id))
        if occ_id is not None:
            ns_lookup[ns] = occ_id
    return entity_lookup, ns_lookup


def _build_association_graph(
    source: BRepModel,
    target: BRepModel,
    *,
    operation: str,
    face_map: Mapping[int, Sequence[int]],
    include_solid_pair: bool,
    deleted_source_faces: frozenset[int] = frozenset(),
    created_target_faces: frozenset[int] = frozenset(),
    edge_map: Mapping[int, Sequence[int]] | None = None,
    vertex_map: Mapping[int, Sequence[int]] | None = None,
    deleted_source_edges: frozenset[int] = frozenset(),
    created_target_edges: frozenset[int] = frozenset(),
    deleted_source_vertices: frozenset[int] = frozenset(),
    created_target_vertices: frozenset[int] = frozenset(),
) -> AssociationGraph:
    """Build a deterministic occurrence-qualified AssociationGraph with honest coverage."""
    source_rev = cad_revision_from_brep_model(source)
    target_rev = cad_revision_from_brep_model(target)
    src_ent, src_ns = _qualified_occurrence_lookup(source, source_rev)
    tgt_ent, tgt_ns = _qualified_occurrence_lookup(target, target_rev)

    certificate_id = canonical_fingerprint(
        {
            "kind": f"native-{operation}-correspondence",
            "source_revision": source_rev.revision_id,
            "target_revision": target_rev.revision_id,
            "face_map": tuple(
                (src, tuple(sorted(set(tgts)))) for src, tgts in sorted(face_map.items())
            ),
            "deleted_source_faces": tuple(sorted(deleted_source_faces)),
            "created_target_faces": tuple(sorted(created_target_faces)),
        }
    )

    pair_set: set[tuple[str, str]] = set()
    declared_deleted_src: set[str] = set()
    declared_created_tgt: set[str] = set()

    src_occs = tuple(source.geometry.iter_occurrences())
    tgt_occs = tuple(target.geometry.iter_occurrences())
    src_occ_paths = tuple(occ.path for occ in src_occs)
    tgt_occ_paths = tuple(occ.path for occ in tgt_occs)
    tgt_path_set = frozenset(tgt_occ_paths)

    # Map every shared assembly container namespace.
    for ns, s_oid in src_ns.items():
        t_oid = tgt_ns.get(ns)
        if t_oid is not None:
            pair_set.add((s_oid, t_oid))

    if include_solid_pair and src_occs and tgt_occs:
        same_paths = bool(src_occ_paths) and all(p in tgt_path_set for p in src_occ_paths)
        if same_paths:
            for occ in src_occs:
                path = occ.path
                s_sol = src_ent.get(("solid", occ.solid_index, path))
                t_sol = tgt_ent.get(("solid", occ.solid_index, path))
                if s_sol is not None and t_sol is not None:
                    pair_set.add((s_sol, t_sol))
                for src_f, tgt_fs in sorted(face_map.items()):
                    sf_oid = src_ent.get(("face", src_f, path))
                    if sf_oid is None:
                        continue
                    for tgt_f in tgt_fs:
                        tf_oid = tgt_ent.get(("face", tgt_f, path))
                        if tf_oid is not None:
                            pair_set.add((sf_oid, tf_oid))
                for df in deleted_source_faces:
                    df_oid = src_ent.get(("face", df, path))
                    if df_oid is not None:
                        declared_deleted_src.add(df_oid)
                for cf in created_target_faces:
                    cf_oid = tgt_ent.get(("face", cf, path))
                    if cf_oid is not None:
                        declared_created_tgt.add(cf_oid)
                if edge_map is not None:
                    for src_e, tgt_es in sorted(edge_map.items()):
                        se_oid = src_ent.get(("edge", src_e, path))
                        if se_oid is None:
                            continue
                        for tgt_e in tgt_es:
                            te_oid = tgt_ent.get(("edge", tgt_e, path))
                            if te_oid is not None:
                                pair_set.add((se_oid, te_oid))
                    for de in deleted_source_edges:
                        de_oid = src_ent.get(("edge", de, path))
                        if de_oid is not None:
                            declared_deleted_src.add(de_oid)
                    for ce in created_target_edges:
                        ce_oid = tgt_ent.get(("edge", ce, path))
                        if ce_oid is not None:
                            declared_created_tgt.add(ce_oid)
                if vertex_map is not None:
                    for src_v, tgt_vs in sorted(vertex_map.items()):
                        sv_oid = src_ent.get(("vertex", src_v, path))
                        if sv_oid is None:
                            continue
                        for tgt_v in tgt_vs:
                            tv_oid = tgt_ent.get(("vertex", tgt_v, path))
                            if tv_oid is not None:
                                pair_set.add((sv_oid, tv_oid))
                    for dv in deleted_source_vertices:
                        dv_oid = src_ent.get(("vertex", dv, path))
                        if dv_oid is not None:
                            declared_deleted_src.add(dv_oid)
                    for cv in created_target_vertices:
                        cv_oid = tgt_ent.get(("vertex", cv, path))
                        if cv_oid is not None:
                            declared_created_tgt.add(cv_oid)
        else:
            # Disconnected shell split: 1 source solid -> K target solids.
            s_path = src_occs[0].path
            s_sol = src_ent.get(("solid", src_occs[0].solid_index, s_path))
            s_ns = src_ns.get(s_path)
            for t_occ in tgt_occs:
                t_sol = tgt_ent.get(("solid", t_occ.solid_index, t_occ.path))
                if s_sol is not None and t_sol is not None:
                    pair_set.add((s_sol, t_sol))
                t_ns_oid = tgt_ns.get(t_occ.path)
                if s_ns is not None and t_ns_oid is not None:
                    pair_set.add((s_ns, t_ns_oid))
            for src_f, tgt_fs in sorted(face_map.items()):
                sf_oid = src_ent.get(("face", src_f, s_path))
                if sf_oid is None:
                    continue
                for tgt_f in tgt_fs:
                    for t_occ in tgt_occs:
                        tf_oid = tgt_ent.get(("face", tgt_f, t_occ.path))
                        if tf_oid is not None:
                            pair_set.add((sf_oid, tf_oid))
            for df in deleted_source_faces:
                df_oid = src_ent.get(("face", df, s_path))
                if df_oid is not None:
                    declared_deleted_src.add(df_oid)
            for cf in created_target_faces:
                for t_occ in tgt_occs:
                    cf_oid = tgt_ent.get(("face", cf, t_occ.path))
                    if cf_oid is not None:
                        declared_created_tgt.add(cf_oid)
            if edge_map is not None:
                for src_e, tgt_es in sorted(edge_map.items()):
                    se_oid = src_ent.get(("edge", src_e, s_path))
                    if se_oid is None:
                        continue
                    for tgt_e in tgt_es:
                        for t_occ in tgt_occs:
                            te_oid = tgt_ent.get(("edge", tgt_e, t_occ.path))
                            if te_oid is not None:
                                pair_set.add((se_oid, te_oid))
                for de in deleted_source_edges:
                    de_oid = src_ent.get(("edge", de, s_path))
                    if de_oid is not None:
                        declared_deleted_src.add(de_oid)
                for ce in created_target_edges:
                    for t_occ in tgt_occs:
                        ce_oid = tgt_ent.get(("edge", ce, t_occ.path))
                        if ce_oid is not None:
                            declared_created_tgt.add(ce_oid)
            if vertex_map is not None:
                for src_v, tgt_vs in sorted(vertex_map.items()):
                    sv_oid = src_ent.get(("vertex", src_v, s_path))
                    if sv_oid is None:
                        continue
                    for tgt_v in tgt_vs:
                        for t_occ in tgt_occs:
                            tv_oid = tgt_ent.get(("vertex", tgt_v, t_occ.path))
                            if tv_oid is not None:
                                pair_set.add((sv_oid, tv_oid))
                for dv in deleted_source_vertices:
                    dv_oid = src_ent.get(("vertex", dv, s_path))
                    if dv_oid is not None:
                        declared_deleted_src.add(dv_oid)
                for cv in created_target_vertices:
                    for t_occ in tgt_occs:
                        cv_oid = tgt_ent.get(("vertex", cv, t_occ.path))
                        if cv_oid is not None:
                            declared_created_tgt.add(cv_oid)
    else:
        # Open-sheet thickening: source entities have path (), target entities live under tgt_occs.
        tgt_paths = tgt_occ_paths if tgt_occ_paths else ((),)
        for t_path in tgt_paths:
            t_ns_oid = tgt_ns.get(t_path)
            if t_ns_oid is not None:
                declared_created_tgt.add(t_ns_oid)
        for t_occ in tgt_occs:
            t_sol = tgt_ent.get(("solid", t_occ.solid_index, t_occ.path))
            if t_sol is not None:
                declared_created_tgt.add(t_sol)
        for src_f, tgt_fs in sorted(face_map.items()):
            sf_oid = src_ent.get(("face", src_f, ()))
            if sf_oid is None:
                continue
            for tgt_f in tgt_fs:
                for t_path in tgt_paths:
                    tf_oid = tgt_ent.get(("face", tgt_f, t_path))
                    if tf_oid is not None:
                        pair_set.add((sf_oid, tf_oid))
        for cf in created_target_faces:
            for t_path in tgt_paths:
                cf_oid = tgt_ent.get(("face", cf, t_path))
                if cf_oid is not None:
                    declared_created_tgt.add(cf_oid)

    mapped_src = {s for s, _ in pair_set}
    mapped_tgt = {t for _, t in pair_set}
    declared_deleted_src -= mapped_src
    declared_created_tgt -= mapped_tgt

    unresolved_src = frozenset(
        occ.occurrence_id
        for occ in source_rev.occurrences
        if occ.occurrence_id not in mapped_src
        and occ.occurrence_id not in declared_deleted_src
    )
    unresolved_tgt = frozenset(
        occ.occurrence_id
        for occ in target_rev.occurrences
        if occ.occurrence_id not in mapped_tgt
        and occ.occurrence_id not in declared_created_tgt
    )

    # Every face/solid must be explicitly mapped, deleted, or created for exhaustive coverage;
    # untracked lower-dimensional entities (edges/vertices when not explicitly mapped) remain
    # in unresolved_source_ids/unresolved_target_ids so they resolve UNRESOLVED, never falsely deleted/created.
    src_faces_solids_resolved = not any(
        occ.kind in ("solid", "face") and occ.occurrence_id in unresolved_src
        for occ in source_rev.occurrences
    )
    tgt_faces_solids_resolved = not any(
        occ.kind in ("solid", "face") and occ.occurrence_id in unresolved_tgt
        for occ in target_rev.occurrences
    )

    correspondences = tuple(
        OccurrenceCorrespondence(
            src_id,
            tgt_id,
            canonical_fingerprint(
                {
                    "kind": f"native-{operation}-edge",
                    "certificate": certificate_id,
                    "source": src_id,
                    "target": tgt_id,
                }
            ),
        )
        for src_id, tgt_id in sorted(pair_set)
    )
    transaction = OccurrenceCorrespondenceTransaction(
        certificate_id,
        source_rev.revision_id,
        target_rev.revision_id,
        correspondences,
        unresolved_src,
        unresolved_tgt,
        AssociationCoverageEvidence(
            src_faces_solids_resolved,
            tgt_faces_solids_resolved,
            certificate_id,
            f"native-{operation}",
        ),
    )
    return AssociationGraph(source_rev, target_rev, transaction)


def _merge_two_shell_solid(
    outer: BRepModel,
    inner: BRepModel,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
    assembly_graph: BRepAssemblyGraph | None = None,
) -> BRepModel:
    """Combine an outer closed solid and an inner closed cavity into one 2-shell solid."""
    go, gi = outer.geometry, inner.geometry
    nv_o = go.vertex_points.shape[0]
    nc_o = len(go.curves)
    ne_o = len(go.edge_curves)
    nce_o = len(go.coedge_edges)
    nf_o = len(go.face_loops)

    vertex_points = np.concatenate(
        (
            np.asarray(go.vertex_points, dtype=np.float64),
            np.asarray(gi.vertex_points, dtype=np.float64),
        ),
        axis=0,
    )
    edge_ranges = np.concatenate(
        (
            np.asarray(go.edge_ranges, dtype=np.float64),
            np.asarray(gi.edge_ranges, dtype=np.float64),
        ),
        axis=0,
    )
    edge_curves = go.edge_curves + tuple(
        -1 if idx < 0 else idx + nc_o for idx in gi.edge_curves
    )
    edge_vertices = go.edge_vertices + tuple(
        (a + nv_o, b + nv_o) for a, b in gi.edge_vertices
    )
    coedge_edges = go.coedge_edges + tuple(e + ne_o for e in gi.coedge_edges)
    face_loops = go.face_loops + tuple(
        tuple(tuple(ce + nce_o for ce in loop) for loop in loops)
        for loops in gi.face_loops
    )
    shell_faces = go.shell_faces + tuple(
        tuple(face + nf_o for face in faces) for faces in gi.shell_faces
    )
    shell_orientations = go.shell_orientations + tuple(
        tuple(-sign for sign in signs) for signs in gi.shell_orientations
    )
    solid_shells = (tuple(range(len(shell_faces))),)

    ev_gaps: tuple[tuple[float, float], ...] | None = None
    if go.edge_vertex_gap_bounds is not None or gi.edge_vertex_gap_bounds is not None:
        ev_gaps = (go.edge_vertex_gap_bounds or ((0.0, 0.0),) * ne_o) + (
            gi.edge_vertex_gap_bounds or ((0.0, 0.0),) * len(gi.edge_curves)
        )
    ef_gaps: tuple[float, ...] | None = None
    if go.edge_face_gap_bounds is not None or gi.edge_face_gap_bounds is not None:
        ef_gaps = (go.edge_face_gap_bounds or (0.0,) * nce_o) + (
            gi.edge_face_gap_bounds or (0.0,) * len(gi.coedge_edges)
        )

    geometry = BRepGeometry(
        vertex_points=vertex_points,
        vertex_exact_points=go.vertex_exact_points + gi.vertex_exact_points,
        vertex_roots=go.vertex_roots + gi.vertex_roots,
        edge_endpoint_roots=go.edge_endpoint_roots + gi.edge_endpoint_roots,
        coedge_endpoint_roots=go.coedge_endpoint_roots + gi.coedge_endpoint_roots,
        edge_vertex_gap_bounds=ev_gaps,
        edge_face_gap_bounds=ef_gaps,
        curves=go.curves + gi.curves,
        edge_curves=edge_curves,
        edge_ranges=edge_ranges,
        edge_vertices=edge_vertices,
        pcurves=go.pcurves + gi.pcurves,
        coedge_edges=coedge_edges,
        coedge_senses=go.coedge_senses + gi.coedge_senses,
        face_loops=face_loops,
        shell_faces=shell_faces,
        shell_orientations=shell_orientations,
        solid_shells=solid_shells,
        assembly_graph=assembly_graph,
    )
    patches = outer.patches + inner.patches
    bounds = np.concatenate(
        (
            np.asarray(outer.parameter_bounds, dtype=np.float64),
            np.asarray(inner.parameter_bounds, dtype=np.float64),
        ),
        axis=0,
    )
    orientations = np.concatenate(
        (
            np.asarray(outer.orientation, dtype=np.float64),
            np.asarray(inner.orientation, dtype=np.float64),
        ),
        axis=0,
    )
    tags = outer.physical_tags + tuple(f"inner:{tag}" for tag in inner.physical_tags)
    trims = outer.trim_domains + inner.trim_domains
    return assemble_brep_model(
        geometry,
        patches,
        bounds,
        orientations,
        tags,
        coordinate_contract=outer.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )


# ---------------------------------------------------------------------------
# Exact rational planar variable-offset & rim shelling


def _is_affine_edge_curve(curve: AbstractCurve, /) -> bool:
    match curve:
        case LineCurve() | ExactLineCurve():
            return True
        case BSplineCurve(degree=1):
            return curve.control_points.shape[0] == 2 and float(
                np.asarray(curve.weights)[0]
            ) == float(np.asarray(curve.weights)[1])
        case _:
            return False


def _extract_planar_planes(
    model: BRepModel, /
) -> tuple[tuple[PlanePatch, ...], tuple[_Plane, ...]] | None:
    """Return rational oriented face planes if every face is a rational plane."""
    carriers: list[PlanePatch] = []
    for patch in model.patches:
        carrier = planar_carrier(patch)
        if carrier is None:
            return None
        carriers.append(carrier)
    orientations = np.asarray(model.orientation, dtype=np.float64)
    shell_signs = model.geometry.topology.solid_face_orientations[0]
    face_shell_sign = {
        face: sign
        for face, sign in zip(
            model.geometry.topology.solid_faces[0], shell_signs, strict=True
        )
    }
    planes: list[_Plane] = []
    for face, patch in enumerate(carriers):
        sign = int(orientations[face]) * face_shell_sign.get(face, 1)
        try:
            normal = _normal(patch, sign, face=face)
        except ValueError:
            return None
        origin = rational_vector(np.asarray(patch.origin, dtype=np.float64))
        planes.append((normal, _dot(normal, origin)))
    return tuple(carriers), tuple(planes)


def _solve_variable_planar_vertices(
    geometry: BRepGeometry,
    planes: tuple[_Plane, ...],
    deltas: tuple[Fraction, ...],
    /,
) -> tuple[_ExactVec3, ...]:
    """Solve exact incident-plane intersections for per-face signed offsets."""
    incident: list[set[int]] = [set() for _ in range(geometry.vertex_points.shape[0])]
    for face, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for coedge in loop:
                edge = geometry.coedge_edges[coedge]
                curve_idx = geometry.edge_curves[edge]
                if curve_idx < 0 or not _is_affine_edge_curve(geometry.curves[curve_idx]):
                    raise ValueError(
                        "Planar shelling requires affine line edges on planar solids."
                    )
                for vertex in geometry.edge_vertices[edge]:
                    incident[vertex].add(face)
    shifted_heights = tuple(
        height + delta for (_, height), delta in zip(planes, deltas, strict=True)
    )
    vertices: list[_ExactVec3] = []
    for faces in incident:
        candidate: _ExactVec | None = None
        for triple in combinations(sorted(faces), 3):
            matrix = tuple(planes[face][0] for face in triple)
            if determinant_exact(matrix) != 0:
                candidate = _solve(
                    matrix, tuple(shifted_heights[face] for face in triple)
                )
                break
        if candidate is None:
            raise ValueError(
                "Planar shelling requires three independent incident planes at each vertex."
            )
        for face in faces:
            if _dot3(planes[face][0], candidate) != shifted_heights[face]:
                raise ValueError(
                    "Planar shelling encountered a non-simple vertex whose offset planes do not concur."
                )
        vertices.append((candidate[0], candidate[1], candidate[2]))
    return tuple(vertices)


def _face_loops_vertices(
    geometry: BRepGeometry, /
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    all_faces: list[tuple[tuple[int, ...], ...]] = []
    for loops in geometry.face_loops:
        ordered: list[tuple[int, ...]] = []
        for loop in loops:
            corners: list[int] = []
            for coedge in loop:
                edge = geometry.coedge_edges[coedge]
                sense = geometry.coedge_senses[coedge]
                corners.append(geometry.edge_vertices[edge][0 if sense == 1 else 1])
            ordered.append(tuple(corners))
        all_faces.append(tuple(ordered))
    return tuple(all_faces)


def _closed_face_contains_exact(
    normal: _ExactVec,
    loops: tuple[tuple[_ExactVec, ...], ...],
    point: _ExactVec,
    /,
) -> bool:
    magnitudes = tuple(abs(value) for value in normal)
    dropped = magnitudes.index(max(magnitudes))
    kept = tuple(axis for axis in range(3) if axis != dropped)
    target = (point[kept[0]], point[kept[1]])
    projected = tuple(
        tuple((corner[kept[0]], corner[kept[1]]) for corner in loop) for loop in loops
    )
    for loop in projected:
        for idx, start in enumerate(loop):
            end = loop[(idx + 1) % len(loop)]
            if on_segment(target, (start, end)):
                return True
    return sum(inside_loop(target, loop) for loop in projected) % 2 == 1


def _box_exact(points: Sequence[_ExactVec], /) -> _Box:
    return tuple(
        (min(pt[axis] for pt in points), max(pt[axis] for pt in points))
        for axis in range(3)
    )


def _boxes_overlap(first: _Box, second: _Box, /) -> bool:
    return all(a[0] <= b[1] and b[0] <= a[1] for a, b in zip(first, second, strict=True))


def _segments_intersect_exact_3d(
    a: _ExactVec, b: _ExactVec, c: _ExactVec, d: _ExactVec, /
) -> bool:
    """Exact rational test for whether 3D closed segments [a, b] and [c, d] intersect."""
    u_vec = _sub(b, a)
    v_vec = _sub(d, c)
    w_vec = _sub(a, c)
    uu, uv, vv = _dot3(u_vec, u_vec), _dot3(u_vec, v_vec), _dot3(v_vec, v_vec)
    det = uu * vv - uv * uv
    if det != _ZERO:
        cross = rational_cross(u_vec, v_vec)
        if _dot3(w_vec, cross) != _ZERO:
            return False
        uw, vw = _dot3(u_vec, w_vec), _dot3(v_vec, w_vec)
        s_num = uv * vw - vv * uw
        t_num = uu * vw - uv * uw
        return _ZERO <= s_num <= det and _ZERO <= t_num <= det
    # Parallel / collinear (det == 0): check collinearity and 1D overlap.
    if uu == _ZERO:
        if vv == _ZERO:
            return a == c
        if rational_cross(w_vec, v_vec) != (_ZERO, _ZERO, _ZERO):
            return False
        proj = _dot3(w_vec, v_vec)
        return _ZERO <= proj <= vv
    if rational_cross(w_vec, u_vec) != (_ZERO, _ZERO, _ZERO):
        return False
    tc = _dot3(_sub(c, a), u_vec)
    td = _dot3(_sub(d, a), u_vec)
    lo_t, hi_t = (tc, td) if tc <= td else (td, tc)
    return max(lo_t, _ZERO) <= min(hi_t, uu)


def _moving_edges_cross_in_unit_interval(
    a0: _ExactVec,
    va: _ExactVec,
    b0: _ExactVec,
    vb: _ExactVec,
    c0: _ExactVec,
    vc: _ExactVec,
    d0: _ExactVec,
    vd: _ExactVec,
    /,
) -> bool:
    """Detect whether linearly moving 3D segments [A(s), B(s)] and [C(s), D(s)] intersect for s in (0, 1]."""
    u0 = _sub(b0, a0)
    du = _sub(vb, va)
    v0 = _sub(d0, c0)
    dv = _sub(vd, vc)
    w0 = _sub(a0, c0)
    dw = _sub(va, vc)

    # Exact cubic coplanarity polynomial f(s) = W(s) . (U(s) x V(s)) = c0 + c1 s + c2 s^2 + c3 s^3.
    q0 = rational_cross(u0, v0)
    q1_a = rational_cross(u0, dv)
    q1_b = rational_cross(du, v0)
    q1 = (q1_a[0] + q1_b[0], q1_a[1] + q1_b[1], q1_a[2] + q1_b[2])
    q2 = rational_cross(du, dv)
    c_0 = _dot3(w0, q0)
    c_1 = _dot3(w0, q1) + _dot3(dw, q0)
    c_2 = _dot3(w0, q2) + _dot3(dw, q1)
    c_3 = _dot3(dw, q2)

    def eval_pt(p0: _ExactVec, vp: _ExactVec, s: Fraction) -> _ExactVec:
        return (p0[0] + s * vp[0], p0[1] + s * vp[1], p0[2] + s * vp[2])

    def eval_f(s: Fraction) -> Fraction:
        return c_0 + s * (c_1 + s * (c_2 + s * c_3))

    if c_0 == _ZERO and c_1 == _ZERO and c_2 == _ZERO and c_3 == _ZERO:
        # Coplanar for all s: a crossing in (0, 1) without crossing at s = 1 requires
        # an endpoint of one segment to lie on the carrier line of the other at some s in (0, 1].
        cand_roots: list[Fraction] = [_ONE]
        endpoint_tests = (
            (a0, va, c0, vc, v0, dv),
            (b0, vb, c0, vc, v0, dv),
            (c0, vc, a0, va, u0, du),
            (d0, vd, a0, va, u0, du),
        )
        for p0, vp, q_start, vq, dir0, ddir in endpoint_tests:
            r0 = _sub(p0, q_start)
            dr = _sub(vp, vq)
            x0 = rational_cross(r0, dir0)
            x1a = rational_cross(r0, ddir)
            x1b = rational_cross(dr, dir0)
            x1 = (x1a[0] + x1b[0], x1a[1] + x1b[1], x1a[2] + x1b[2])
            x2 = rational_cross(dr, ddir)
            for ax in range(3):
                qa, qb, qc = x2[ax], x1[ax], x0[ax]
                if qa == _ZERO:
                    if qb != _ZERO:
                        r = -qc / qb
                        if _ZERO < r <= _ONE:
                            cand_roots.append(r)
                else:
                    disc = qb * qb - Fraction(4) * qa * qc
                    if disc >= _ZERO:
                        af, bf, df = float(qa), float(qb), sqrt(float(disc))
                        for r_f in ((-bf - df) / (2.0 * af), (-bf + df) / (2.0 * af)):
                            if 0.0 < r_f <= 1.0:
                                cand_roots.append(Fraction.from_float(r_f))
        for r in cand_roots:
            if _segments_intersect_exact_3d(
                eval_pt(a0, va, r),
                eval_pt(b0, vb, r),
                eval_pt(c0, vc, r),
                eval_pt(d0, vd, r),
            ):
                return True
        # Also test midpoint of (0, 1) in case two segments cross identically over an interval.
        return _segments_intersect_exact_3d(
            eval_pt(a0, va, Fraction(1, 2)),
            eval_pt(b0, vb, Fraction(1, 2)),
            eval_pt(c0, vc, Fraction(1, 2)),
            eval_pt(d0, vd, Fraction(1, 2)),
        )

    # Isolate all monotone intervals of cubic f(s) on [0, 1] using exact f'(s) = c1 + 2 c2 s + 3 c3 s^2.
    breaks: list[Fraction] = [_ZERO, _ONE]
    da = Fraction(3) * c_3
    db = Fraction(2) * c_2
    dc = c_1
    if da == _ZERO:
        if db != _ZERO:
            crit = -dc / db
            if _ZERO < crit < _ONE:
                breaks.append(crit)
    else:
        disc = db * db - Fraction(4) * da * dc
        if disc >= _ZERO:
            # Conservative rational bracket around each critical point.
            daf, dbf, sq = float(da), float(db), sqrt(float(disc))
            for rf in ((-dbf - sq) / (2.0 * daf), (-dbf + sq) / (2.0 * daf)):
                if 0.0 < rf < 1.0:
                    breaks.append(Fraction.from_float(rf))
    breaks = sorted(set(breaks))

    # Convert coefficients to float arrays for fast interval bounding on narrowed root brackets.
    a0_f = np.asarray(tuple(float(v) for v in a0), dtype=np.float64)
    va_f = np.asarray(tuple(float(v) for v in va), dtype=np.float64)
    u0_f = np.asarray(tuple(float(v) for v in u0), dtype=np.float64)
    du_f = np.asarray(tuple(float(v) for v in du), dtype=np.float64)
    c0_f = np.asarray(tuple(float(v) for v in c0), dtype=np.float64)
    vc_f = np.asarray(tuple(float(v) for v in vc), dtype=np.float64)
    v0_f = np.asarray(tuple(float(v) for v in v0), dtype=np.float64)
    dv_f = np.asarray(tuple(float(v) for v in dv), dtype=np.float64)
    w0_f = a0_f - c0_f
    dw_f = va_f - vc_f

    def bracket_may_intersect(s_lo: Fraction, s_hi: Fraction) -> bool:
        s_iv = (fraction_down(s_lo), fraction_up(s_hi))
        u_iv = _iv_vec3_add(
            _iv_vec3_const(u0_f), _iv_vec3_scale(s_iv, _iv_vec3_const(du_f))
        )
        v_iv = _iv_vec3_add(
            _iv_vec3_const(v0_f), _iv_vec3_scale(s_iv, _iv_vec3_const(dv_f))
        )
        w_iv = _iv_vec3_add(
            _iv_vec3_const(w0_f), _iv_vec3_scale(s_iv, _iv_vec3_const(dw_f))
        )
        uu_iv = _iv_vec3_dot(u_iv, u_iv)
        uv_iv = _iv_vec3_dot(u_iv, v_iv)
        vv_iv = _iv_vec3_dot(v_iv, v_iv)
        det_iv = _iv_sub(_iv_mul(uu_iv, vv_iv), _iv_mul(uv_iv, uv_iv))
        if det_iv[0] <= 0.0:
            return True
        uw_iv = _iv_vec3_dot(u_iv, w_iv)
        vw_iv = _iv_vec3_dot(v_iv, w_iv)
        sn_iv = _iv_sub(_iv_mul(uv_iv, vw_iv), _iv_mul(vv_iv, uw_iv))
        tn_iv = _iv_sub(_iv_mul(uu_iv, vw_iv), _iv_mul(uv_iv, uw_iv))
        if sn_iv[1] < 0.0 or sn_iv[0] > det_iv[1]:
            return False
        if tn_iv[1] < 0.0 or tn_iv[0] > det_iv[1]:
            return False
        return True

    for lo, hi in zip(breaks, breaks[1:], strict=False):
        flo, fhi = eval_f(lo), eval_f(hi)
        if flo == _ZERO and lo > _ZERO:
            if _segments_intersect_exact_3d(
                eval_pt(a0, va, lo),
                eval_pt(b0, vb, lo),
                eval_pt(c0, vc, lo),
                eval_pt(d0, vd, lo),
            ):
                return True
        if fhi == _ZERO and hi > _ZERO:
            if _segments_intersect_exact_3d(
                eval_pt(a0, va, hi),
                eval_pt(b0, vb, hi),
                eval_pt(c0, vc, hi),
                eval_pt(d0, vd, hi),
            ):
                return True
        if (flo < _ZERO and fhi > _ZERO) or (flo > _ZERO and fhi < _ZERO):
            a_b, b_b = lo, hi
            fa_b = flo
            for _ in range(44):
                if not bracket_may_intersect(a_b, b_b):
                    break
                mid = (a_b + b_b) / 2
                fm = eval_f(mid)
                if fm == _ZERO:
                    if _segments_intersect_exact_3d(
                        eval_pt(a0, va, mid),
                        eval_pt(b0, vb, mid),
                        eval_pt(c0, vc, mid),
                        eval_pt(d0, vd, mid),
                    ):
                        return True
                    break
                if (fa_b < _ZERO and fm < _ZERO) or (fa_b > _ZERO and fm > _ZERO):
                    a_b, fa_b = mid, fm
                else:
                    b_b = mid
            else:
                if bracket_may_intersect(a_b, b_b):
                    return True
    return False


def _certify_variable_planar_motion(
    model: BRepModel,
    planes: tuple[_Plane, ...],
    origin_verts: tuple[_ExactVec3, ...],
    shifted_verts: tuple[_ExactVec3, ...],
    deltas: tuple[Fraction, ...],
    /,
) -> str | None:
    """Certify positive edge directions and non-incident separation along s in [0, 1]."""
    geometry = model.geometry
    for edge_idx, (first, last) in enumerate(geometry.edge_vertices):
        old_vec = _sub(origin_verts[last], origin_verts[first])
        new_vec = _sub(shifted_verts[last], shifted_verts[first])
        dot_val = _dot3(old_vec, new_vec)
        if dot_val == 0:
            return (
                f"Shell thickness causes edge {edge_idx} to vanish (opposite walls meet)."
            )
        if dot_val < 0:
            return (
                f"Shell thickness exceeds local half-span and reverses edge {edge_idx}."
            )

    face_loops = _face_loops_vertices(geometry)
    face_vertex_sets = tuple(
        frozenset(v for loop in loops for v in loop) for loops in face_loops
    )
    velocity = tuple(_sub(b, a) for a, b in zip(origin_verts, shifted_verts, strict=True))

    def pt_at(vertex: int, s: Fraction) -> _ExactVec:
        return tuple(
            origin_verts[vertex][axis] + s * velocity[vertex][axis] for axis in range(3)
        )

    # Check exact vertex-face collision roots in (0, 1].
    for face, (normal, height) in enumerate(planes):
        rate_f = deltas[face]
        for vertex in range(len(origin_verts)):
            if vertex in face_vertex_sets[face]:
                continue
            gap0 = _dot3(normal, origin_verts[vertex]) - height
            closing = _dot3(normal, velocity[vertex]) - rate_f
            if closing == 0:
                if gap0 == 0:
                    loops_now = tuple(
                        tuple(shifted_verts[v] for v in loop) for loop in face_loops[face]
                    )
                    if _closed_face_contains_exact(
                        normal, loops_now, shifted_verts[vertex]
                    ):
                        return f"Non-incident vertex {vertex} collides with face {face}."
                continue
            root = -gap0 / closing
            if _ZERO < root <= _ONE:
                loops_at = tuple(
                    tuple(pt_at(v, root) for v in loop) for loop in face_loops[face]
                )
                if _closed_face_contains_exact(normal, loops_at, pt_at(vertex, root)):
                    return (
                        f"Wall collision between vertex {vertex} and face {face} "
                        f"at fraction {float(root):.6g} of requested thickness."
                    )

    # Check exact edge-edge crossings during s in (0, 1] AND overlaps (including det == 0) at s = 1.
    edges = geometry.edge_vertices
    swept_boxes = tuple(
        _box_exact((origin_verts[a], origin_verts[b], shifted_verts[a], shifted_verts[b]))
        for a, b in edges
    )
    for e1, e2 in combinations(range(len(edges)), 2):
        a, b = edges[e1]
        c, d = edges[e2]
        if a in (c, d) or b in (c, d):
            continue
        if not _boxes_overlap(swept_boxes[e1], swept_boxes[e2]):
            continue
        if _segments_intersect_exact_3d(
            shifted_verts[a], shifted_verts[b], shifted_verts[c], shifted_verts[d]
        ):
            return f"Non-incident edges {e1} and {e2} intersect or overlap at requested thickness."
        if _moving_edges_cross_in_unit_interval(
            origin_verts[a],
            velocity[a],
            origin_verts[b],
            velocity[b],
            origin_verts[c],
            velocity[c],
            origin_verts[d],
            velocity[d],
        ):
            return f"Non-incident edges {e1} and {e2} cross in 3D during shell thickness motion."

    # Check exact 3D edge-piercing-face-interior at s = 1.
    face_boxes_1 = tuple(
        _box_exact(tuple(shifted_verts[v] for loop in loops for v in loop))
        for loops in face_loops
    )
    edge_boxes_1 = tuple(
        _box_exact((shifted_verts[a], shifted_verts[b])) for a, b in edges
    )
    for face, (normal, height) in enumerate(planes):
        h1 = height + deltas[face]
        loops_1 = tuple(
            tuple(shifted_verts[v] for v in loop) for loop in face_loops[face]
        )
        f_verts = face_vertex_sets[face]
        for e_idx, (a, b) in enumerate(edges):
            if a in f_verts or b in f_verts:
                continue
            if not _boxes_overlap(edge_boxes_1[e_idx], face_boxes_1[face]):
                continue
            da = _dot3(normal, shifted_verts[a]) - h1
            db = _dot3(normal, shifted_verts[b]) - h1
            if (da < _ZERO < db) or (db < _ZERO < da):
                t_hit = -da / (db - da)
                ab = _sub(shifted_verts[b], shifted_verts[a])
                p_hit = tuple(shifted_verts[a][ax] + t_hit * ab[ax] for ax in range(3))
                if _closed_face_contains_exact(normal, loops_1, p_hit):
                    return f"Edge {e_idx} pierces non-incident face {face} at requested thickness."
    return None


def _project_plane_uv(
    origin: _ExactVec,
    first_axis: _ExactVec,
    second_axis: _ExactVec,
    point: _ExactVec,
    /,
) -> tuple[Fraction, Fraction]:
    gram = (
        (_dot(first_axis, first_axis), _dot(first_axis, second_axis)),
        (_dot(second_axis, first_axis), _dot(second_axis, second_axis)),
    )
    disp = _sub(point, origin)
    uv = _solve(gram, (_dot(first_axis, disp), _dot(second_axis, disp)))
    return uv[0], uv[1]


def _normalize_rational_axis(axis: _ExactVec, /) -> _ExactVec:
    """Normalize a rational vector to unit length when its norm is an exact rational."""
    sq = _dot(axis, axis)
    num, den = isqrt(sq.numerator), isqrt(sq.denominator)
    if num > 0 and num * num == sq.numerator and den * den == sq.denominator:
        length = Fraction(num, den)
        unit = tuple(v / length for v in axis)
        if all(Fraction.from_float(float(v)) == v for v in unit):
            return unit
    return axis


def _planar_face_stage_from_loops(
    builder: _Builder,
    patch: PlanePatch,
    orientation: int,
    tag: str,
    loop_edges: Sequence[Sequence[tuple[int, int]]],
    exact_points: Mapping[int, _ExactVec3],
    /,
) -> tuple[int, list[tuple[int, float]]]:
    """Stage one planar face from pre-built exact edges, returning (face_idx, coedge_gaps)."""
    first_edge = loop_edges[0][0][0]
    anchor_vid = builder.edge_vertices[first_edge][0]
    origin_exact = exact_points[anchor_vid]
    first_axis = _normalize_rational_axis(
        rational_vector(np.asarray(patch.first_axis, dtype=np.float64))
    )
    second_axis = _normalize_rational_axis(
        rational_vector(np.asarray(patch.second_axis, dtype=np.float64))
    )
    origin_num = tuple(float(v) for v in origin_exact)
    origin_rep = tuple(Fraction.from_float(v) for v in origin_num)
    staged_patch = PlanePatch(
        origin_num,
        tuple(float(v) for v in first_axis),
        tuple(float(v) for v in second_axis),
    )

    uv_cache: dict[int, tuple[Fraction, Fraction]] = {}
    for loop in loop_edges:
        for edge_idx, _ in loop:
            for vid in builder.edge_vertices[edge_idx]:
                if vid not in uv_cache:
                    uv_cache[vid] = _project_plane_uv(
                        origin_exact, first_axis, second_axis, exact_points[vid]
                    )

    coedge_loops: list[list[int]] = []
    coedge_gaps: list[tuple[int, float]] = []
    for loop in loop_edges:
        ce_loop: list[int] = []
        for edge_idx, sense in loop:
            start_v, end_v = builder.edge_vertices[edge_idx]
            uv0 = uv_cache[start_v]
            uv1 = uv_cache[end_v]
            duv = (uv1[0] - uv0[0], uv1[1] - uv0[1])
            pcurve = LineCurve(
                (float(uv0[0]), float(uv0[1])),
                (float(duv[0]), float(duv[1])),
            )
            ce = builder.coedge(edge_idx, sense, pcurve)
            ce_loop.append(ce)
            # Compute exact rounding gap between lifted pcurve and exact edge endpoints.
            pc_o = rational_vector(np.asarray(pcurve.origin, dtype=np.float64))
            pc_d = rational_vector(np.asarray(pcurve.direction, dtype=np.float64))
            max_gap = 0.0
            for t_val, vid in ((_ZERO, start_v), (_ONE, end_v)):
                u = pc_o[0] + t_val * pc_d[0]
                v = pc_o[1] + t_val * pc_d[1]
                lifted = tuple(
                    origin_rep[ax] + u * first_axis[ax] + v * second_axis[ax]
                    for ax in range(3)
                )
                gap = rounding_norm(_sub(lifted, exact_points[vid]))
                if gap > max_gap:
                    max_gap = gap
            coedge_gaps.append((ce, max_gap))
        coedge_loops.append(ce_loop)

    pts_uv = np.asarray(
        [[float(uv[0]), float(uv[1])] for uv in uv_cache.values()], dtype=np.float64
    )
    box = np.stack((pts_uv.min(axis=0), pts_uv.max(axis=0)))
    face_idx = builder.face(staged_patch, box, orientation, tag, coedge_loops)
    return face_idx, coedge_gaps


def _assemble_planar_offset_solid(
    model: BRepModel,
    carriers: tuple[PlanePatch, ...],
    vertices: tuple[_ExactVec3, ...],
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepModel:
    """Assemble an exact topology-preserving planar offset solid."""
    geometry = model.geometry
    builder = _Builder()
    exact_map: dict[int, _ExactVec3] = {}
    for pt in vertices:
        vid = builder.vertex(tuple(float(v) for v in pt), exact_point=pt)
        exact_map[vid] = pt
    for first, last in geometry.edge_vertices:
        builder.edge(
            ExactLineCurve(vertices[first], vertices[last]), 0.0, 1.0, first, last
        )

    all_gaps: dict[int, float] = {}
    orientations = np.asarray(model.orientation, dtype=np.float64)
    for face, patch in enumerate(carriers):
        loops_spec = tuple(
            tuple((geometry.coedge_edges[ce], geometry.coedge_senses[ce]) for ce in loop)
            for loop in geometry.face_loops[face]
        )
        _, face_gaps = _planar_face_stage_from_loops(
            builder,
            patch,
            int(orientations[face]),
            model.physical_tags[face],
            loops_spec,
            exact_map,
        )
        for ce, g in face_gaps:
            all_gaps[ce] = g

    ev_gaps = publish_endpoint_rounding(builder)
    ef_list = [all_gaps.get(ce, 0.0) for ce in range(len(builder.coedge_edges))]
    ef_gaps = tuple(ef_list) if any(ef_list) else None
    (
        staged_geom,
        staged_patches,
        staged_bounds,
        staged_orients,
        staged_tags,
        staged_trims,
    ) = builder.geometry(
        solid=True,
        shell_faces=geometry.shell_faces,
        shell_orientations=geometry.shell_orientations,
        solid_shells=geometry.solid_shells,
        edge_vertex_gap_bounds=ev_gaps,
        edge_face_gap_bounds=ef_gaps,
    )
    return assemble_brep_model(
        staged_geom,
        staged_patches,
        staged_bounds,
        staged_orients,
        staged_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=staged_trims,
    )


def _trace_directed_cycles(
    directed_edges: Sequence[tuple[int, int, int, int]], /
) -> list[list[tuple[int, int]]]:
    """Partition directed edges (start_v, end_v, edge_id, sense) into closed cycles."""
    outgoing: dict[int, list[tuple[int, int, int]]] = {}
    for start_v, end_v, edge_id, sense in directed_edges:
        outgoing.setdefault(start_v, []).append((end_v, edge_id, sense))
    cycles: list[list[tuple[int, int]]] = []
    while True:
        start = next((v for v, lst in outgoing.items() if lst), None)
        if start is None:
            break
        cycle: list[tuple[int, int]] = []
        curr = start
        while True:
            next_list = outgoing.get(curr)
            if not next_list:
                raise ValueError(
                    "Rim wall coedge graph failed to close into valid loops."
                )
            nxt, edge_id, sense = next_list.pop(0)
            cycle.append((edge_id, sense))
            curr = nxt
            if curr == start:
                break
        cycles.append(cycle)
    return cycles


def _build_planar_shell_graph(
    geometry: BRepGeometry,
    outer_verts: tuple[_ExactVec3, ...],
    inner_verts: tuple[_ExactVec3, ...],
    kept_faces: tuple[int, ...],
    removed_indices: frozenset[int],
    /,
) -> tuple[
    _Builder,
    dict[int, _ExactVec3],
    set[int],
    dict[int, int],
    dict[int, int],
    dict[int, int],
    dict[int, int],
    dict[int, int],
]:
    edge_faces: list[list[int]] = [[] for _ in geometry.edge_vertices]
    for face, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for ce in loop:
                edge_faces[geometry.coedge_edges[ce]].append(face)

    active_edges: set[int] = {
        geometry.coedge_edges[ce]
        for face in kept_faces
        for loop in geometry.face_loops[face]
        for ce in loop
    }
    active_vertices: set[int] = {
        v for edge in active_edges for v in geometry.edge_vertices[edge]
    }

    builder = _Builder()
    exact_map: dict[int, _ExactVec3] = {}
    v_out_map: dict[int, int] = {}
    v_in_map: dict[int, int] = {}
    for v in sorted(active_vertices):
        po, pi_ = outer_verts[v], inner_verts[v]
        vo = builder.vertex(tuple(float(c) for c in po), exact_point=po)
        v_out_map[v] = vo
        exact_map[vo] = po
        if pi_ == po:
            v_in_map[v] = vo
        else:
            vi = builder.vertex(tuple(float(c) for c in pi_), exact_point=pi_)
            v_in_map[v] = vi
            exact_map[vi] = pi_

    e_out_map: dict[int, int] = {}
    e_in_map: dict[int, int] = {}
    for e in sorted(active_edges):
        a, b = geometry.edge_vertices[e]
        e_out_map[e] = builder.edge(
            ExactLineCurve(outer_verts[a], outer_verts[b]),
            0.0,
            1.0,
            v_out_map[a],
            v_out_map[b],
        )
        e_in_map[e] = builder.edge(
            ExactLineCurve(inner_verts[a], inner_verts[b]),
            0.0,
            1.0,
            v_in_map[a],
            v_in_map[b],
        )

    conn_edge_map: dict[int, int] = {}
    for e, faces in enumerate(edge_faces):
        if (
            len(faces) == 2
            and faces[0] in removed_indices
            and faces[1] in removed_indices
        ):
            for v in geometry.edge_vertices[e]:
                if (
                    v in active_vertices
                    and v_out_map[v] != v_in_map[v]
                    and v not in conn_edge_map
                ):
                    conn_edge_map[v] = builder.edge(
                        ExactLineCurve(outer_verts[v], inner_verts[v]),
                        0.0,
                        1.0,
                        v_out_map[v],
                        v_in_map[v],
                    )

    return (
        builder,
        exact_map,
        active_edges,
        v_out_map,
        v_in_map,
        e_out_map,
        e_in_map,
        conn_edge_map,
    )


def _partition_connected_face_shells(
    builder: _Builder, /
) -> tuple[
    tuple[tuple[int, ...], ...] | None,
    tuple[tuple[int, ...], ...] | None,
    tuple[tuple[int, ...], ...] | None,
]:
    """Partition staged faces into connected shell components by shared edges."""
    num_faces = len(builder.faces)
    if num_faces == 0:
        return None, None, None
    edge_to_faces: dict[int, list[int]] = {}
    for f_idx, face in enumerate(builder.faces):
        for loop in face.loops:
            for ce in loop:
                e_idx = builder.coedge_edges[ce]
                edge_to_faces.setdefault(e_idx, []).append(f_idx)
    visited = [False] * num_faces
    components: list[tuple[int, ...]] = []
    for start in range(num_faces):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque((start,))
        visited[start] = True
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for loop in builder.faces[curr].loops:
                for ce in loop:
                    for nb in edge_to_faces[builder.coedge_edges[ce]]:
                        if not visited[nb]:
                            visited[nb] = True
                            queue.append(nb)
        components.append(tuple(sorted(comp)))
    if len(components) <= 1:
        return None, None, None
    shell_faces = tuple(components)
    shell_orients = tuple((1,) * len(c) for c in components)
    solid_shells = tuple((idx,) for idx in range(len(components)))
    return shell_faces, shell_orients, solid_shells


def _verify_closed_manifold_builder(builder: _Builder, /) -> None:
    """Verify every staged edge has two opposite-oriented incident coedges."""
    counts: dict[int, list[int]] = {}
    for face in builder.faces:
        f_orient = face.orientation
        for loop in face.loops:
            for ce in loop:
                e_idx = builder.coedge_edges[ce]
                counts.setdefault(e_idx, []).append(builder.coedge_senses[ce] * f_orient)
    for e_idx, senses in counts.items():
        if len(senses) != 2 or senses[0] + senses[1] != 0:
            raise ValueError(
                f"Planar shell topology is non-manifold along edge {e_idx} (incident senses {senses!r})."
            )


def _group_rim_cycles_into_faces(
    builder: _Builder,
    patch: PlanePatch,
    eff_orient: int,
    rim_cycles: Sequence[list[tuple[int, int]]],
    exact_map: Mapping[int, _ExactVec3],
    /,
) -> list[list[list[tuple[int, int]]]]:
    """Group planar rim cycles into (outer, *holes) face loop sets using exact 2D area & nesting."""
    if len(rim_cycles) <= 1:
        return [[list(c)] for c in rim_cycles]
    first_edge = rim_cycles[0][0][0]
    anchor = exact_map[builder.edge_vertices[first_edge][0]]
    ax1 = _normalize_rational_axis(
        rational_vector(np.asarray(patch.first_axis, dtype=np.float64))
    )
    ax2 = _normalize_rational_axis(
        rational_vector(np.asarray(patch.second_axis, dtype=np.float64))
    )

    def cycle_uv_poly(
        cycle: Sequence[tuple[int, int]],
    ) -> tuple[tuple[Fraction, Fraction], ...]:
        pts: list[tuple[Fraction, Fraction]] = []
        for edge_idx, sense in cycle:
            a, b = builder.edge_vertices[edge_idx]
            vid = a if sense == 1 else b
            u, v = _project_plane_uv(anchor, ax1, ax2, exact_map[vid])
            pts.append((u, v))
        return tuple(pts)

    def signed_area2(poly: Sequence[tuple[Fraction, Fraction]]) -> Fraction:
        acc = _ZERO
        n = len(poly)
        for i in range(n):
            p0, p1 = poly[i], poly[(i + 1) % n]
            acc += p0[0] * p1[1] - p1[0] * p0[1]
        return acc

    outers: list[tuple[int, Fraction, tuple[tuple[Fraction, Fraction], ...]]] = []
    holes: list[tuple[int, tuple[tuple[Fraction, Fraction], ...]]] = []
    del eff_orient
    for idx, cyc in enumerate(rim_cycles):
        poly = cycle_uv_poly(cyc)
        area2 = signed_area2(poly)
        if area2 == _ZERO:
            raise ValueError(
                "Degenerate zero-area rim cycle encountered during shelling."
            )
        if area2 > _ZERO:
            outers.append((idx, area2, poly))
        else:
            holes.append((idx, poly))
    if not outers:
        raise ValueError("Rim cycles contain no positively oriented outer boundary loop.")

    groups: dict[int, list[list[tuple[int, int]]]] = {
        o_idx: [list(rim_cycles[o_idx])] for o_idx, _, _ in outers
    }
    for h_idx, h_poly in holes:
        probe = h_poly[0]
        enclosing = [
            (o_area, o_idx)
            for o_idx, o_area, o_poly in outers
            if inside_loop(probe, o_poly)
        ]
        if not enclosing:
            raise ValueError(
                "Inner rim hole loop does not lie inside any outer rim loop."
            )
        _, owner = min(enclosing)
        groups[owner].append(list(rim_cycles[h_idx]))
    return [groups[o_idx] for o_idx, _, _ in sorted(outers)]


def _planar_rim_directed_edges(
    geometry: BRepGeometry,
    r_face: int,
    active_edges: set[int],
    v_out_map: dict[int, int],
    v_in_map: dict[int, int],
    e_out_map: dict[int, int],
    e_in_map: dict[int, int],
    conn_edge_map: dict[int, int],
    builder: _Builder,
    outer_verts: tuple[_ExactVec3, ...],
    inner_verts: tuple[_ExactVec3, ...],
    /,
) -> list[tuple[int, int, int, int]]:
    directed: list[tuple[int, int, int, int]] = []
    used_out_starts: set[int] = set()
    used_out_ends: set[int] = set()
    for loop in geometry.face_loops[r_face]:
        for ce in loop:
            e = geometry.coedge_edges[ce]
            if e not in active_edges:
                continue
            sense = geometry.coedge_senses[ce]
            a, b = geometry.edge_vertices[e]
            src_start, src_end = (a, b) if sense == 1 else (b, a)
            directed.append(
                (v_out_map[src_start], v_out_map[src_end], e_out_map[e], sense)
            )
            directed.append((v_in_map[src_end], v_in_map[src_start], e_in_map[e], -sense))
            used_out_starts.add(src_start)
            used_out_ends.add(src_end)
    if not directed:
        return []
    for v in sorted(used_out_starts | used_out_ends):
        if (v in used_out_ends) != (v in used_out_starts):
            if v not in conn_edge_map:
                if v_out_map[v] == v_in_map[v]:
                    raise ValueError(
                        f"Zero-thickness pinch at removed-face contact vertex {v}."
                    )
                conn_edge_map[v] = builder.edge(
                    ExactLineCurve(outer_verts[v], inner_verts[v]),
                    0.0,
                    1.0,
                    v_out_map[v],
                    v_in_map[v],
                )
            if v in used_out_ends and v not in used_out_starts:
                directed.append((v_out_map[v], v_in_map[v], conn_edge_map[v], 1))
            elif v in used_out_starts and v not in used_out_ends:
                directed.append((v_in_map[v], v_out_map[v], conn_edge_map[v], -1))
    return directed


def _assemble_planar_shelled_solid(
    model: BRepModel,
    carriers: tuple[PlanePatch, ...],
    outer_verts: tuple[_ExactVec3, ...],
    inner_verts: tuple[_ExactVec3, ...],
    removed_indices: frozenset[int],
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> tuple[
    BRepModel,
    dict[int, list[int]],
    frozenset[int],
    dict[int, list[int]],
    frozenset[int],
    frozenset[int],
    dict[int, list[int]],
    frozenset[int],
]:
    """Assemble exact outer kept faces, reversed inner kept faces, and planar rim walls."""
    geometry = model.geometry
    orientations = np.asarray(model.orientation, dtype=np.float64)
    shell_signs = {
        face: sign
        for face, sign in zip(
            geometry.topology.solid_faces[0],
            geometry.topology.solid_face_orientations[0],
            strict=True,
        )
    }
    kept_faces = tuple(f for f in range(len(carriers)) if f not in removed_indices)
    (
        builder,
        exact_map,
        active_edges,
        v_out_map,
        v_in_map,
        e_out_map,
        e_in_map,
        conn_edge_map,
    ) = _build_planar_shell_graph(
        geometry, outer_verts, inner_verts, kept_faces, removed_indices
    )

    all_gaps: dict[int, float] = {}
    face_map: dict[int, list[int]] = {}
    created_rim_faces: list[int] = []

    for face in kept_faces:
        eff_orient = int(orientations[face]) * shell_signs.get(face, 1)
        out_loops = tuple(
            tuple(
                (e_out_map[geometry.coedge_edges[ce]], geometry.coedge_senses[ce])
                for ce in loop
            )
            for loop in geometry.face_loops[face]
        )
        in_loops = tuple(
            tuple(
                (e_in_map[geometry.coedge_edges[ce]], geometry.coedge_senses[ce])
                for ce in loop
            )
            for loop in geometry.face_loops[face]
        )
        f_out_idx, gaps_out = _planar_face_stage_from_loops(
            builder,
            carriers[face],
            eff_orient,
            f"outer:{model.physical_tags[face]}",
            out_loops,
            exact_map,
        )
        f_in_idx, gaps_in = _planar_face_stage_from_loops(
            builder,
            carriers[face],
            -eff_orient,
            f"inner:{model.physical_tags[face]}",
            in_loops,
            exact_map,
        )
        face_map[face] = [f_out_idx, f_in_idx]
        for ce, g in (*gaps_out, *gaps_in):
            all_gaps[ce] = g

    for r_face in sorted(removed_indices):
        directed = _planar_rim_directed_edges(
            geometry,
            r_face,
            active_edges,
            v_out_map,
            v_in_map,
            e_out_map,
            e_in_map,
            conn_edge_map,
            builder,
            outer_verts,
            inner_verts,
        )
        if not directed:
            continue
        eff_orient = int(orientations[r_face]) * shell_signs.get(r_face, 1)
        rim_cycles = _trace_directed_cycles(directed)
        face_groups = _group_rim_cycles_into_faces(
            builder, carriers[r_face], eff_orient, rim_cycles, exact_map
        )
        for g_idx, loop_group in enumerate(face_groups):
            tag = (
                f"rim:{model.physical_tags[r_face]}"
                if len(face_groups) == 1
                else f"rim:{model.physical_tags[r_face]}:{g_idx}"
            )
            f_rim, gaps_rim = _planar_face_stage_from_loops(
                builder,
                carriers[r_face],
                eff_orient,
                tag,
                loop_group,
                exact_map,
            )
            created_rim_faces.append(f_rim)
            for ce, g in gaps_rim:
                all_gaps[ce] = g

    _verify_closed_manifold_builder(builder)
    shell_faces, shell_orients, solid_shells = _partition_connected_face_shells(builder)
    ev_gaps = publish_endpoint_rounding(builder)
    ef_list = [all_gaps.get(ce, 0.0) for ce in range(len(builder.coedge_edges))]
    ef_gaps = tuple(ef_list) if any(ef_list) else None
    (
        staged_geom,
        staged_patches,
        staged_bounds,
        staged_orients,
        staged_tags,
        staged_trims,
    ) = builder.geometry(
        solid=True,
        shell_faces=shell_faces,
        shell_orientations=shell_orients,
        solid_shells=solid_shells,
        edge_vertex_gap_bounds=ev_gaps,
        edge_face_gap_bounds=ef_gaps,
    )
    published = assemble_brep_model(
        staged_geom,
        staged_patches,
        staged_bounds,
        staged_orients,
        staged_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=staged_trims,
    )
    edge_map = {e: [e_out_map[e], e_in_map[e]] for e in sorted(active_edges)}
    deleted_edges = frozenset(
        e for e in range(len(geometry.edge_vertices)) if e not in active_edges
    )
    created_edges = frozenset(conn_edge_map.values())
    active_vertices = set(v_out_map.keys())
    vertex_map = {
        v: [v_out_map[v]] if v_in_map[v] == v_out_map[v] else [v_out_map[v], v_in_map[v]]
        for v in sorted(active_vertices)
    }
    deleted_vertices = frozenset(
        v for v in range(geometry.topology.num_vertices) if v not in active_vertices
    )
    return (
        published,
        face_map,
        frozenset(created_rim_faces),
        edge_map,
        deleted_edges,
        created_edges,
        vertex_map,
        deleted_vertices,
    )


# ---------------------------------------------------------------------------
# Exact rational NURBS rounded-corner box outward shelling


@dataclass(frozen=True, slots=True)
class _AxisAlignedBoxInfo:
    lower: _ExactVec3
    upper: _ExactVec3
    # Map (axis, side) -> face index, where axis in {0, 1, 2} and side in {-1, +1}.
    side_to_face: dict[tuple[int, int], int]
    face_to_side: dict[int, tuple[int, int]]


def _detect_axis_aligned_box(
    model: BRepModel, planes: tuple[_Plane, ...], /
) -> _AxisAlignedBoxInfo | None:
    if len(planes) != 6 or model.geometry.topology.num_vertices != 8:
        return None
    side_to_face: dict[tuple[int, int], int] = {}
    face_to_side: dict[int, tuple[int, int]] = {}
    bounds_lo: list[Fraction | None] = [None, None, None]
    bounds_hi: list[Fraction | None] = [None, None, None]
    for face, (normal, height) in enumerate(planes):
        nonzero = [ax for ax in range(3) if normal[ax] != 0]
        if len(nonzero) != 1:
            return None
        ax = nonzero[0]
        val = normal[ax]
        if val not in (-_ONE, _ONE):
            return None
        side = 1 if val > 0 else -1
        if (ax, side) in side_to_face:
            return None
        side_to_face[(ax, side)] = face
        face_to_side[face] = (ax, side)
        if side == -1:
            bounds_lo[ax] = -height
        else:
            bounds_hi[ax] = height
    if any(v is None for v in (*bounds_lo, *bounds_hi)):
        return None
    lo = (
        bounds_lo[0] if bounds_lo[0] is not None else _ZERO,
        bounds_lo[1] if bounds_lo[1] is not None else _ZERO,
        bounds_lo[2] if bounds_lo[2] is not None else _ZERO,
    )
    hi = (
        bounds_hi[0] if bounds_hi[0] is not None else _ZERO,
        bounds_hi[1] if bounds_hi[1] is not None else _ZERO,
        bounds_hi[2] if bounds_hi[2] is not None else _ZERO,
    )
    if any(hi[ax] <= lo[ax] for ax in range(3)):
        return None
    return _AxisAlignedBoxInfo(lo, hi, side_to_face, face_to_side)


def _bernstein_mul_2d_exact(
    a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]], /
) -> list[list[Fraction]]:
    """Exact 2D tensor-product Bernstein polynomial multiplication."""
    da, ea = len(a) - 1, len(a[0]) - 1
    db, eb = len(b) - 1, len(b[0]) - 1
    du, dv = da + db, ea + eb
    out = [[_ZERO] * (dv + 1) for _ in range(du + 1)]
    for i in range(da + 1):
        ci_a = comb(da, i)
        for j in range(ea + 1):
            val = a[i][j]
            if val == _ZERO:
                continue
            w_a = val * (ci_a * comb(ea, j))
            for k in range(db + 1):
                ci_b = comb(db, k)
                for m in range(eb + 1):
                    out[i + k][j + m] += w_a * b[k][m] * (ci_b * comb(eb, m))
    for i in range(du + 1):
        ci_d = comb(du, i)
        for j in range(dv + 1):
            out[i][j] = out[i][j] / (ci_d * comb(dv, j))
    return out


def _bernstein_du_exact(a: Sequence[Sequence[Fraction]], /) -> list[list[Fraction]]:
    d = len(a) - 1
    e = len(a[0]) - 1
    return [
        [Fraction(d) * (a[i + 1][j] - a[i][j]) for j in range(e + 1)] for i in range(d)
    ]


def _bernstein_dv_exact(a: Sequence[Sequence[Fraction]], /) -> list[list[Fraction]]:
    d = len(a) - 1
    e = len(a[0]) - 1
    return [
        [Fraction(e) * (a[i][j + 1] - a[i][j]) for j in range(e)] for i in range(d + 1)
    ]


def _bernstein_add_2d_exact(
    a: Sequence[Sequence[Fraction]],
    b: Sequence[Sequence[Fraction]],
    sign: int = 1,
    /,
) -> list[list[Fraction]]:
    return [[a[i][j] + sign * b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _certify_unit_octant_bernstein_bounds(
    qx_pts: tuple[tuple[_ExactVec3, ...], ...], /
) -> tuple[float, float, float]:
    """Compute exact zero-dependency Bernstein bounds (unit_rad_ub, ang_ub, unit_jac_lb)."""
    x_b = [[pt[0] for pt in row] for row in qx_pts]
    y_b = [[pt[1] for pt in row] for row in qx_pts]
    z_b = [[pt[2] for pt in row] for row in qx_pts]

    r2 = _bernstein_add_2d_exact(
        _bernstein_add_2d_exact(
            _bernstein_mul_2d_exact(x_b, x_b), _bernstein_mul_2d_exact(y_b, y_b), 1
        ),
        _bernstein_mul_2d_exact(z_b, z_b),
        1,
    )
    r2_m1 = [[val - _ONE for val in row] for row in r2]
    r2_min = min(val for row in r2 for val in row)
    r2_max = max(val for row in r2 for val in row)
    max_abs_r2_m1 = max(abs(val) for row in r2_m1 for val in row)
    r_lo = _iv_sqrt_nonneg((fraction_down(r2_min), fraction_up(r2_min)))[0]
    r_hi = _iv_sqrt_nonneg((fraction_down(r2_max), fraction_up(r2_max)))[1]
    denom_rad = _iv_add((r_lo, r_lo), (1.0, 1.0))
    unit_rad_ub = _iv_div_pos(
        (fraction_down(max_abs_r2_m1), fraction_up(max_abs_r2_m1)), denom_rad
    )[1]

    xu, yu, zu = (
        _bernstein_du_exact(x_b),
        _bernstein_du_exact(y_b),
        _bernstein_du_exact(z_b),
    )
    xv, yv, zv = (
        _bernstein_dv_exact(x_b),
        _bernstein_dv_exact(y_b),
        _bernstein_dv_exact(z_b),
    )
    nx = _bernstein_add_2d_exact(
        _bernstein_mul_2d_exact(yu, zv), _bernstein_mul_2d_exact(zu, yv), -1
    )
    ny = _bernstein_add_2d_exact(
        _bernstein_mul_2d_exact(zu, xv), _bernstein_mul_2d_exact(xu, zv), -1
    )
    nz = _bernstein_add_2d_exact(
        _bernstein_mul_2d_exact(xu, yv), _bernstein_mul_2d_exact(yu, xv), -1
    )
    ndp = _bernstein_add_2d_exact(
        _bernstein_add_2d_exact(
            _bernstein_mul_2d_exact(nx, x_b), _bernstein_mul_2d_exact(ny, y_b), 1
        ),
        _bernstein_mul_2d_exact(nz, z_b),
        1,
    )
    ndp_min = min(val for row in ndp for val in row)
    ndp_lo = fraction_down(ndp_min)
    if ndp_lo <= 0.0:
        return unit_rad_ub, pi, 0.0

    cx = _bernstein_add_2d_exact(
        _bernstein_mul_2d_exact(ny, z_b), _bernstein_mul_2d_exact(nz, y_b), -1
    )
    cy = _bernstein_add_2d_exact(
        _bernstein_mul_2d_exact(nz, x_b), _bernstein_mul_2d_exact(nx, z_b), -1
    )
    cz = _bernstein_add_2d_exact(
        _bernstein_mul_2d_exact(nx, y_b), _bernstein_mul_2d_exact(ny, x_b), -1
    )
    cx_hi = fraction_up(max(abs(v) for row in cx for v in row))
    cy_hi = fraction_up(max(abs(v) for row in cy for v in row))
    cz_hi = fraction_up(max(abs(v) for row in cz for v in row))
    c_sq = _iv_add(
        _iv_add(
            _iv_mul((cx_hi, cx_hi), (cx_hi, cx_hi)),
            _iv_mul((cy_hi, cy_hi), (cy_hi, cy_hi)),
        ),
        _iv_mul((cz_hi, cz_hi), (cz_hi, cz_hi)),
    )
    c_hi = _iv_sqrt_nonneg(c_sq)[1]
    ang_ub = float(np.nextafter(atan2(c_hi, ndp_lo), np.inf))
    unit_jac_lb = _iv_div_pos((ndp_lo, ndp_lo), (r_hi, r_hi))[0]
    return unit_rad_ub, ang_ub, unit_jac_lb


_OCTANT_CACHE: dict[
    int,
    tuple[
        tuple[
            tuple[tuple[tuple[_ExactVec3, ...], ...], tuple[tuple[Fraction, ...], ...]],
            ...,
        ],
        float,
        float,
        float,
    ],
] = {}


def _equiangular_unit_octant_certified(
    deg: int = 6, /
) -> tuple[
    tuple[
        tuple[tuple[tuple[_ExactVec3, ...], ...], tuple[tuple[Fraction, ...], ...]],
        ...,
    ],
    float,
    float,
    float,
]:
    """Build unit-weight polynomial Bezier octant grids with exact Bernstein error bounds."""
    cached = _OCTANT_CACHE.get(deg)
    if cached is not None:
        return cached
    knots = np.asarray([0.0] * (deg + 1) + [1.0] * (deg + 1), dtype=np.float64)
    nodes = 0.5 * (1.0 - np.cos(pi * np.arange(deg + 1, dtype=np.float64) / deg))
    nodes[0], nodes[-1] = 0.0, 1.0
    mat = np.stack(
        [_bspline_basis_row(knots, deg, deg + 1, float(u)) for u in nodes.tolist()],
        axis=0,
    )
    inv_mat = np.linalg.inv(mat)

    tangents = np.tan(0.25 * pi * nodes)
    tangents[0], tangents[-1] = 0.0, 1.0
    aa, bb = np.meshgrid(tangents, tangents, indexing="ij")
    inv_r = 1.0 / np.sqrt(1.0 + aa * aa + bb * bb)
    samp_x = np.stack((inv_r, aa * inv_r, bb * inv_r), axis=-1)
    ctrl_x = np.einsum("ia,abk,jb->ijk", inv_mat, samp_x, inv_mat)
    sym_0 = 0.5 * (ctrl_x[:, :, 0] + ctrl_x[:, :, 0].T)
    sym_1 = 0.5 * (ctrl_x[:, :, 1] + ctrl_x[:, :, 2].T)
    ctrl_x[:, :, 0] = sym_0
    ctrl_x[:, :, 1] = sym_1
    ctrl_x[:, :, 2] = sym_1.T
    ctrl_x[0, :, 1] = 0.0
    ctrl_x[:, 0, 2] = 0.0
    ctrl_x[0, 0] = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)

    ctrl_y = ctrl_x[:, :, (1, 0, 2)].copy()
    ctrl_z = ctrl_x[:, :, (2, 1, 0)].copy()
    unit_wts = tuple((_ONE,) * (deg + 1) for _ in range(deg + 1))

    def to_exact_grid(arr: np.ndarray) -> tuple[tuple[_ExactVec3, ...], ...]:
        return tuple(
            tuple(
                (
                    Fraction.from_float(float(arr[i, j, 0])),
                    Fraction.from_float(float(arr[i, j, 1])),
                    Fraction.from_float(float(arr[i, j, 2])),
                )
                for j in range(deg + 1)
            )
            for i in range(deg + 1)
        )

    qx_pts = to_exact_grid(ctrl_x)
    octant = (
        (qx_pts, unit_wts),
        (to_exact_grid(ctrl_y), unit_wts),
        (to_exact_grid(ctrl_z), unit_wts),
    )
    unit_rad_ub, ang_ub, unit_jac_lb = _certify_unit_octant_bernstein_bounds(qx_pts)
    result = (octant, unit_rad_ub, ang_ub, unit_jac_lb)
    _OCTANT_CACHE[deg] = result
    return result


def _bspline_patch_from_exact(
    pts_exact: tuple[tuple[_ExactVec3, ...], ...],
    wts_exact: tuple[tuple[Fraction, ...], ...],
    /,
) -> BSplineSurfacePatch:
    nu, nv = len(pts_exact), len(pts_exact[0])
    pu, pv = nu - 1, nv - 1
    uk_exact = (_ZERO,) * (pu + 1) + (_ONE,) * (pu + 1)
    vk_exact = (_ZERO,) * (pv + 1) + (_ONE,) * (pv + 1)
    pts_num = np.asarray(
        [[[float(c) for c in pt] for pt in row] for row in pts_exact], dtype=np.float64
    )
    wts_num = np.asarray([[float(w) for w in row] for row in wts_exact], dtype=np.float64)
    return BSplineSurfacePatch(
        pts_num,
        wts_num,
        [float(k) for k in uk_exact],
        [float(k) for k in vk_exact],
        pu,
        pv,
        exact_control_points=pts_exact,
        exact_weights=wts_exact,
        exact_u_knots=uk_exact,
        exact_v_knots=vk_exact,
    )


def _bspline_curve_from_exact(
    pts_exact: tuple[_ExactVec3, ...],
    wts_exact: tuple[Fraction, ...],
    /,
) -> BSplineCurve:
    n = len(pts_exact)
    deg = n - 1
    knots_exact = (_ZERO,) * (deg + 1) + (_ONE,) * (deg + 1)
    pts_num = np.asarray([[float(c) for c in pt] for pt in pts_exact], dtype=np.float64)
    wts_num = np.asarray([float(w) for w in wts_exact], dtype=np.float64)
    return BSplineCurve(
        pts_num,
        wts_num,
        [float(k) for k in knots_exact],
        deg,
        exact_control_points=pts_exact,
        exact_weights=wts_exact,
        exact_knots=knots_exact,
    )


def _transform_octant_grid(
    pts: tuple[tuple[_ExactVec3, ...], ...],
    corner: _ExactVec3,
    signs: tuple[int, int, int],
    radius: Fraction,
    /,
) -> tuple[tuple[_ExactVec3, ...], ...]:
    sx, sy, sz = Fraction(signs[0]), Fraction(signs[1]), Fraction(signs[2])
    return tuple(
        tuple(
            (
                corner[0] + sx * radius * pt[0],
                corner[1] + sy * radius * pt[1],
                corner[2] + sz * radius * pt[2],
            )
            for pt in row
        )
        for row in pts
    )


type _UnitArcHalf = tuple[tuple[_ExactVec3, ...], tuple[Fraction, ...]]
type _UnitArcPair = tuple[_UnitArcHalf, _UnitArcHalf]

_UNIT_BOX = np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64)
_UNIT_PC_BOT = (LineCurve((0.0, 0.0), (1.0, 0.0)), LineCurve((1.0, 0.0), (-1.0, 0.0)))
_UNIT_PC_RIGHT = (LineCurve((1.0, 0.0), (0.0, 1.0)), LineCurve((1.0, 1.0), (0.0, -1.0)))
_UNIT_PC_TOP = (LineCurve((0.0, 1.0), (1.0, 0.0)), LineCurve((1.0, 1.0), (-1.0, 0.0)))
_UNIT_PC_LEFT = (LineCurve((0.0, 0.0), (0.0, 1.0)), LineCurve((0.0, 1.0), (0.0, -1.0)))


def _exact_scalar_fraction(val: ExactScalar, /) -> Fraction:
    return val if isinstance(val, Fraction) else Fraction.from_float(float(val))


def _make_axis_plane(
    axis: int, side: int, coord: Fraction, /
) -> tuple[PlanePatch, tuple[int, int]]:
    axes = [0, 1, 2]
    axes.remove(axis)
    u_ax, v_ax = axes[0], axes[1]
    e_u = [0.0, 0.0, 0.0]
    e_v = [0.0, 0.0, 0.0]
    e_u[u_ax] = 1.0
    e_v[v_ax] = 1.0
    if (float(np.cross(e_u, e_v)[axis]) > 0.0) != (side > 0):
        u_ax, v_ax = v_ax, u_ax
        e_u, e_v = e_v, e_u
    orig = [_ZERO, _ZERO, _ZERO]
    orig[axis] = coord
    patch = PlanePatch(
        (float(orig[0]), float(orig[1]), float(orig[2])),
        tuple(e_u),
        tuple(e_v),
    )
    return patch, (u_ax, v_ax)


def _line_pcurve_2d(
    start: tuple[Fraction, Fraction],
    end: tuple[Fraction, Fraction],
    sense: int,
    /,
) -> LineCurve:
    s_uv, e_uv = (start, end) if sense == 1 else (end, start)
    return LineCurve(
        (float(s_uv[0]), float(s_uv[1])),
        (float(e_uv[0] - s_uv[0]), float(e_uv[1] - s_uv[1])),
    )


class _RoundedBoxSession:
    """Mutable vertex/edge/face deduplication session for rounded-box shell assembly."""

    __slots__ = ("builder", "vertex_cache", "exact_map", "edge_cache", "line_edge_cache")

    def __init__(self) -> None:
        self.builder = _Builder()
        self.vertex_cache: dict[_ExactVec3, int] = {}
        self.exact_map: dict[int, _ExactVec3] = {}
        self.edge_cache: dict[
            tuple[int, int, tuple[tuple[_ExactVec3, Fraction], ...]], tuple[int, int]
        ] = {}
        self.line_edge_cache: dict[tuple[int, int], tuple[int, int]] = {}

    def get_vertex(self, pt: _ExactVec3) -> int:
        vid = self.vertex_cache.get(pt)
        if vid is None:
            vid = self.builder.vertex(
                (float(pt[0]), float(pt[1]), float(pt[2])), exact_point=pt
            )
            self.vertex_cache[pt] = vid
            self.exact_map[vid] = pt
        return vid

    def get_line_edge(self, a_pt: _ExactVec3, b_pt: _ExactVec3) -> tuple[int, int]:
        va, vb = self.get_vertex(a_pt), self.get_vertex(b_pt)
        hit = self.line_edge_cache.get((va, vb))
        if hit is not None:
            return hit
        rev = self.line_edge_cache.get((vb, va))
        if rev is not None:
            return rev[0], -rev[1]
        eid = self.builder.edge(
            ExactLineCurve(self.exact_map[va], self.exact_map[vb]), 0.0, 1.0, va, vb
        )
        self.line_edge_cache[(va, vb)] = (eid, 1)
        return eid, 1

    def get_bspline_edge(
        self, pts: tuple[_ExactVec3, ...], wts: tuple[Fraction, ...]
    ) -> tuple[int, int]:
        va, vb = self.get_vertex(pts[0]), self.get_vertex(pts[-1])
        key_fwd = (va, vb, tuple(zip(pts, wts, strict=True)))
        hit = self.edge_cache.get(key_fwd)
        if hit is not None:
            return hit
        key_rev = (vb, va, tuple(zip(reversed(pts), reversed(wts), strict=True)))
        rev = self.edge_cache.get(key_rev)
        if rev is not None:
            return rev[0], -rev[1]
        curve = _bspline_curve_from_exact(pts, wts)
        eid = self.builder.edge(curve, 0.0, 1.0, va, vb)
        self.edge_cache[key_fwd] = (eid, 1)
        return eid, 1

    def _bound_edge(
        self,
        c_pts: tuple[tuple[ExactScalar, ...], ...],
        c_wts: tuple[ExactScalar, ...],
    ) -> tuple[int, int]:
        pts_f: tuple[_ExactVec3, ...] = tuple(
            (
                _exact_scalar_fraction(p[0]),
                _exact_scalar_fraction(p[1]),
                _exact_scalar_fraction(p[2]),
            )
            for p in c_pts
        )
        wts_f: tuple[Fraction, ...] = tuple(_exact_scalar_fraction(w) for w in c_wts)
        if len(pts_f) == 2 and wts_f[0] == wts_f[1]:
            return self.get_line_edge(pts_f[0], pts_f[1])
        return self.get_bspline_edge(pts_f, wts_f)

    def add_bspline_quad_face(
        self,
        pts_grid: tuple[tuple[_ExactVec3, ...], ...],
        wts_grid: tuple[tuple[Fraction, ...], ...],
        outward_dir: tuple[float, float, float],
        tag: str,
    ) -> int:
        patch = _bspline_patch_from_exact(pts_grid, wts_grid)
        e_bot, s_bot = self._bound_edge(
            tuple(r[0] for r in pts_grid), tuple(r[0] for r in wts_grid)
        )
        e_right, s_right = self._bound_edge(tuple(pts_grid[-1]), tuple(wts_grid[-1]))
        e_top, s_top = self._bound_edge(
            tuple(r[-1] for r in pts_grid), tuple(r[-1] for r in wts_grid)
        )
        e_left, s_left = self._bound_edge(tuple(pts_grid[0]), tuple(wts_grid[0]))

        eps_uv = 1.0e-5
        sample_uvs = jnp.asarray(
            (
                (0.5 + eps_uv, 0.5),
                (0.5 - eps_uv, 0.5),
                (0.5, 0.5 + eps_uv),
                (0.5, 0.5 - eps_uv),
            ),
            dtype=jnp.float64,
        )
        evals = np.asarray(patch.evaluate(sample_uvs), dtype=np.float64)
        n_est = np.cross(evals[0] - evals[1], evals[2] - evals[3])
        orient = (
            1
            if float(np.dot(n_est, np.asarray(outward_dir, dtype=np.float64))) >= 0.0
            else -1
        )
        ce_b = self.builder.coedge(e_bot, s_bot, _UNIT_PC_BOT[0 if s_bot == 1 else 1])
        ce_r = self.builder.coedge(
            e_right, s_right, _UNIT_PC_RIGHT[0 if s_right == 1 else 1]
        )
        ce_t = self.builder.coedge(e_top, -s_top, _UNIT_PC_TOP[0 if s_top == 1 else 1])
        ce_l = self.builder.coedge(
            e_left, -s_left, _UNIT_PC_LEFT[0 if s_left == 1 else 1]
        )
        return self.builder.face(
            patch, _UNIT_BOX, orient, tag, [[ce_b, ce_r, ce_t, ce_l]]
        )

    def add_rect_plane_face(
        self,
        axis: int,
        side: int,
        coord: Fraction,
        rect_lo: _ExactVec3,
        rect_hi: _ExactVec3,
        orient: int,
        tag: str,
    ) -> int:
        patch, (u_ax, v_ax) = _make_axis_plane(axis, side, coord)
        u0, u1 = rect_lo[u_ax], rect_hi[u_ax]
        v0, v1 = rect_lo[v_ax], rect_hi[v_ax]
        corners_uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
        corners_3d: list[_ExactVec3] = []
        for u, v in corners_uv:
            p = [_ZERO, _ZERO, _ZERO]
            p[axis] = coord
            p[u_ax] = u
            p[v_ax] = v
            corners_3d.append((p[0], p[1], p[2]))
        ce_loop: list[int] = []
        for idx in range(4):
            nxt = (idx + 1) % 4
            eid, sense = self.get_line_edge(corners_3d[idx], corners_3d[nxt])
            pcurve = _line_pcurve_2d(corners_uv[idx], corners_uv[nxt], sense)
            ce_loop.append(self.builder.coedge(eid, sense, pcurve))
        chart_box = np.asarray(
            ((float(u0), float(v0)), (float(u1), float(v1))), dtype=np.float64
        )
        return self.builder.face(patch, chart_box, orient, tag, [ce_loop])


def _extract_unit_arc_halves(
    unit_octant: tuple[
        tuple[tuple[tuple[_ExactVec3, ...], ...], tuple[tuple[Fraction, ...], ...]], ...
    ],
    /,
) -> dict[int, _UnitArcPair]:
    qx_p, qx_w = unit_octant[0]
    qy_p, qy_w = unit_octant[1]
    qz_p, qz_w = unit_octant[2]
    return {
        0: (
            (qy_p[0], qy_w[0]),
            (
                tuple(reversed(tuple(row[0] for row in qz_p))),
                tuple(reversed(tuple(row[0] for row in qz_w))),
            ),
        ),
        1: (
            (qx_p[0], qx_w[0]),
            (tuple(reversed(qz_p[0])), tuple(reversed(qz_w[0]))),
        ),
        2: (
            (tuple(row[0] for row in qx_p), tuple(row[0] for row in qx_w)),
            (
                tuple(reversed(tuple(row[0] for row in qy_p))),
                tuple(reversed(tuple(row[0] for row in qy_w))),
            ),
        ),
    }


def _add_rounded_box_edge_blends(
    session: _RoundedBoxSession,
    lo: _ExactVec3,
    hi: _ExactVec3,
    kept_sides: frozenset[tuple[int, int]],
    r_out: Fraction,
    unit_arc_halves: dict[int, _UnitArcPair],
    /,
) -> list[int]:
    added: list[int] = []
    for axis in range(3):
        ax_a, ax_b = (ax for ax in range(3) if ax != axis)
        for sa in (-1, 1):
            for sb in (-1, 1):
                if (ax_a, sa) not in kept_sides or (ax_b, sb) not in kept_sides:
                    continue
                signs = [1, 1, 1]
                signs[ax_a] = sa
                signs[ax_b] = sb
                c0 = [lo[0], lo[1], lo[2]]
                c0[ax_a] = lo[ax_a] if sa == -1 else hi[ax_a]
                c0[ax_b] = lo[ax_b] if sb == -1 else hi[ax_b]
                c0[axis] = lo[axis]
                c1 = list(c0)
                c1[axis] = hi[axis]
                out_dir = [0.0, 0.0, 0.0]
                out_dir[ax_a] = float(sa)
                out_dir[ax_b] = float(sb)
                for half_idx, (arc_p, arc_w) in enumerate(unit_arc_halves[axis]):
                    p_start = tuple(
                        (
                            c0[0] + Fraction(signs[0]) * r_out * pt[0],
                            c0[1] + Fraction(signs[1]) * r_out * pt[1],
                            c0[2] + Fraction(signs[2]) * r_out * pt[2],
                        )
                        for pt in arc_p
                    )
                    p_end = tuple(
                        (
                            c1[0] + Fraction(signs[0]) * r_out * pt[0],
                            c1[1] + Fraction(signs[1]) * r_out * pt[1],
                            c1[2] + Fraction(signs[2]) * r_out * pt[2],
                        )
                        for pt in arc_p
                    )
                    pts_grid = tuple((p_start[i], p_end[i]) for i in range(len(arc_p)))
                    wts_grid = tuple((arc_w[i], arc_w[i]) for i in range(len(arc_w)))
                    added.append(
                        session.add_bspline_quad_face(
                            pts_grid,
                            wts_grid,
                            (out_dir[0], out_dir[1], out_dir[2]),
                            f"round_edge:{axis}:{sa}:{sb}:{half_idx}",
                        )
                    )
    return added


def _add_rounded_box_corner_blends(
    session: _RoundedBoxSession,
    lo: _ExactVec3,
    hi: _ExactVec3,
    kept_sides: frozenset[tuple[int, int]],
    r_out: Fraction,
    unit_octant: tuple[
        tuple[tuple[tuple[_ExactVec3, ...], ...], tuple[tuple[Fraction, ...], ...]], ...
    ],
    /,
) -> list[int]:
    added: list[int] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                if not (
                    (0, sx) in kept_sides
                    and (1, sy) in kept_sides
                    and (2, sz) in kept_sides
                ):
                    continue
                corner = (
                    lo[0] if sx == -1 else hi[0],
                    lo[1] if sy == -1 else hi[1],
                    lo[2] if sz == -1 else hi[2],
                )
                for q_idx, (q_pts, q_wts) in enumerate(unit_octant):
                    t_pts = _transform_octant_grid(q_pts, corner, (sx, sy, sz), r_out)
                    added.append(
                        session.add_bspline_quad_face(
                            t_pts,
                            q_wts,
                            (float(sx), float(sy), float(sz)),
                            f"round_corner:{sx}:{sy}:{sz}:{q_idx}",
                        )
                    )
    return added


def _rounded_rim_corner_arcs(
    session: _RoundedBoxSession,
    axis: int,
    u_ax: int,
    v_ax: int,
    coord: Fraction,
    lo: _ExactVec3,
    hi: _ExactVec3,
    su: int,
    sv: int,
    r_out: Fraction,
    p_oe: _ExactVec3,
    arc_halves: _UnitArcPair,
    /,
) -> list[tuple[int, int, int, int, AbstractCurve]]:
    signs_c = [1, 1, 1]
    signs_c[u_ax] = su
    signs_c[v_ax] = sv
    c_pt = [_ZERO, _ZERO, _ZERO]
    c_pt[axis] = coord
    c_pt[u_ax] = lo[u_ax] if su == -1 else hi[u_ax]
    c_pt[v_ax] = lo[v_ax] if sv == -1 else hi[v_ax]
    arc_parts: list[_UnitArcHalf] = [
        (
            tuple(
                (
                    c_pt[0] + Fraction(signs_c[0]) * r_out * pt[0],
                    c_pt[1] + Fraction(signs_c[1]) * r_out * pt[1],
                    c_pt[2] + Fraction(signs_c[2]) * r_out * pt[2],
                )
                for pt in arc_p
            ),
            arc_w,
        )
        for arc_p, arc_w in arc_halves
    ]
    if session.get_vertex(arc_parts[0][0][0]) != session.get_vertex(p_oe):
        arc_parts = [
            (tuple(reversed(p3)), tuple(reversed(aw))) for p3, aw in reversed(arc_parts)
        ]
    segments: list[tuple[int, int, int, int, AbstractCurve]] = []
    for p3, aw in arc_parts:
        eid_a, sense_a = session.get_bspline_edge(p3, aw)
        edge_curve = session.builder.curves[session.builder.edge_curves[eid_a]]
        if not isinstance(edge_curve, BSplineCurve):
            raise RuntimeError("Expected BSplineCurve on rounded rim arc.")
        uv_ctrl = np.asarray(
            [
                [float(pt[u_ax]), float(pt[v_ax])]
                for pt in edge_curve.exact_control_points
            ],
            dtype=np.float64,
        )
        uv_exact = tuple((pt[u_ax], pt[v_ax]) for pt in edge_curve.exact_control_points)
        pc_a = BSplineCurve(
            uv_ctrl,
            edge_curve.weights,
            edge_curve.knots,
            edge_curve.degree,
            exact_control_points=uv_exact,
            exact_weights=edge_curve.exact_weights,
            exact_knots=edge_curve.exact_knots,
        )
        segments.append(
            (session.get_vertex(p3[0]), session.get_vertex(p3[-1]), eid_a, sense_a, pc_a)
        )
    return segments


def _add_rounded_box_rim_face(
    session: _RoundedBoxSession,
    model: BRepModel,
    box: _AxisAlignedBoxInfo,
    r_face: int,
    kept_sides: frozenset[tuple[int, int]],
    r_out: Fraction,
    in_lo: _ExactVec3,
    in_hi: _ExactVec3,
    unit_arc_halves: dict[int, _UnitArcPair],
    /,
) -> list[int]:
    lo, hi = box.lower, box.upper
    axis, side = box.face_to_side[r_face]
    coord = lo[axis] if side == -1 else hi[axis]
    patch, (u_ax, v_ax) = _make_axis_plane(axis, side, coord)

    def from_uv(u: Fraction, v: Fraction) -> _ExactVec3:
        p = [_ZERO, _ZERO, _ZERO]
        p[axis] = coord
        p[u_ax] = u
        p[v_ax] = v
        return p[0], p[1], p[2]

    u0, u1 = lo[u_ax], hi[u_ax]
    v0, v1 = lo[v_ax], hi[v_ax]
    iu0, iu1 = in_lo[u_ax], in_hi[u_ax]
    iv0, iv1 = in_lo[v_ax], in_hi[v_ax]
    side_defs = (
        (v_ax, -1, (u0, v0 - r_out), (u1, v0 - r_out), (iu0, iv0), (iu1, iv0)),
        (u_ax, 1, (u1 + r_out, v0), (u1 + r_out, v1), (iu1, iv0), (iu1, iv1)),
        (v_ax, 1, (u1, v1 + r_out), (u0, v1 + r_out), (iu1, iv1), (iu0, iv1)),
        (u_ax, -1, (u0 - r_out, v1), (u0 - r_out, v0), (iu0, iv1), (iu0, iv0)),
    )
    if not any((s_ax, s_sgn) in kept_sides for s_ax, s_sgn, *_ in side_defs):
        return []

    rim_segments: list[tuple[int, int, int, int, AbstractCurve]] = []
    for s_idx, (s_ax, s_sgn, o_start, o_end, i_start, i_end) in enumerate(side_defs):
        if (s_ax, s_sgn) not in kept_sides:
            continue
        p_os, p_oe = from_uv(*o_start), from_uv(*o_end)
        p_is, p_ie = from_uv(*i_start), from_uv(*i_end)
        eid_o, sense_o = session.get_line_edge(p_os, p_oe)
        rim_segments.append(
            (
                session.get_vertex(p_os),
                session.get_vertex(p_oe),
                eid_o,
                sense_o,
                _line_pcurve_2d(o_start, o_end, sense_o),
            )
        )
        eid_i, sense_i = session.get_line_edge(p_ie, p_is)
        rim_segments.append(
            (
                session.get_vertex(p_ie),
                session.get_vertex(p_is),
                eid_i,
                sense_i,
                _line_pcurve_2d(i_end, i_start, sense_i),
            )
        )
        prev_side = side_defs[(s_idx - 1) % 4]
        next_side = side_defs[(s_idx + 1) % 4]
        if (prev_side[0], prev_side[1]) not in kept_sides:
            eid_c, sense_c = session.get_line_edge(p_is, p_os)
            rim_segments.append(
                (
                    session.get_vertex(p_is),
                    session.get_vertex(p_os),
                    eid_c,
                    sense_c,
                    _line_pcurve_2d(i_start, o_start, sense_c),
                )
            )
        if (next_side[0], next_side[1]) not in kept_sides:
            eid_c, sense_c = session.get_line_edge(p_oe, p_ie)
            rim_segments.append(
                (
                    session.get_vertex(p_oe),
                    session.get_vertex(p_ie),
                    eid_c,
                    sense_c,
                    _line_pcurve_2d(o_end, i_end, sense_c),
                )
            )
        else:
            su = s_sgn if s_ax == u_ax else next_side[1]
            sv = s_sgn if s_ax == v_ax else next_side[1]
            rim_segments.extend(
                _rounded_rim_corner_arcs(
                    session,
                    axis,
                    u_ax,
                    v_ax,
                    coord,
                    lo,
                    hi,
                    su,
                    sv,
                    r_out,
                    p_oe,
                    unit_arc_halves[axis],
                )
            )

    pcurve_by_edge: dict[tuple[int, int], AbstractCurve] = {
        (eid, sgn): pc for _, _, eid, sgn, pc in rim_segments
    }
    rim_cycles = _trace_directed_cycles(
        [(va, vb, eid, sgn) for va, vb, eid, sgn, _ in rim_segments]
    )
    cycle_groups = _group_rim_cycles_into_faces(
        session.builder, patch, 1, rim_cycles, session.exact_map
    )
    u_min = lo[u_ax] - (r_out if (u_ax, -1) in kept_sides else _ZERO)
    u_max = hi[u_ax] + (r_out if (u_ax, 1) in kept_sides else _ZERO)
    v_min = lo[v_ax] - (r_out if (v_ax, -1) in kept_sides else _ZERO)
    v_max = hi[v_ax] + (r_out if (v_ax, 1) in kept_sides else _ZERO)
    for _, _, _, _, pc in rim_segments:
        if isinstance(pc, BSplineCurve):
            for cpt in pc.exact_control_points:
                cu, cv = cpt[0], cpt[1]
                if isinstance(cu, Fraction) and isinstance(cv, Fraction):
                    if cu < u_min:
                        u_min = cu
                    if cu > u_max:
                        u_max = cu
                    if cv < v_min:
                        v_min = cv
                    if cv > v_max:
                        v_max = cv
    chart_box = np.asarray(
        (
            (fraction_down(u_min), fraction_down(v_min)),
            (fraction_up(u_max), fraction_up(v_max)),
        ),
        dtype=np.float64,
    )
    added_faces: list[int] = []
    for g_idx, group in enumerate(cycle_groups):
        ce_loops = [
            [
                session.builder.coedge(eid, sgn, pcurve_by_edge[(eid, sgn)])
                for eid, sgn in cyc
            ]
            for cyc in group
        ]
        tag = (
            f"rim_round:{model.physical_tags[r_face]}"
            if len(cycle_groups) == 1
            else f"rim_round:{model.physical_tags[r_face]}:{g_idx}"
        )
        added_faces.append(session.builder.face(patch, chart_box, 1, tag, ce_loops))
    return added_faces


def _shell_box_rounded(
    model: BRepModel,
    box: _AxisAlignedBoxInfo,
    removed_indices: frozenset[int],
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    degree: int = 6,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> tuple[BRepModel, dict[int, list[int]], frozenset[int], float, float, float]:
    """Construct a certified polynomial Bezier rounded-corner outward/symmetric box shell."""
    d_lo_f, d_hi_f = _signed_offset_bounds(thickness, direction)
    r_out = Fraction.from_float(d_hi_f)
    r_in = Fraction.from_float(-d_lo_f)
    lo, hi = box.lower, box.upper
    kept_sides = frozenset(
        side for side, face in box.side_to_face.items() if face not in removed_indices
    )
    in_lo: _ExactVec3 = (
        lo[0] + (r_in if (0, -1) in kept_sides else _ZERO),
        lo[1] + (r_in if (1, -1) in kept_sides else _ZERO),
        lo[2] + (r_in if (2, -1) in kept_sides else _ZERO),
    )
    in_hi: _ExactVec3 = (
        hi[0] - (r_in if (0, 1) in kept_sides else _ZERO),
        hi[1] - (r_in if (1, 1) in kept_sides else _ZERO),
        hi[2] - (r_in if (2, 1) in kept_sides else _ZERO),
    )

    unit_octant, unit_rad_ub, ang_ub, unit_jac_lb = _equiangular_unit_octant_certified(
        degree
    )
    unit_arc_halves = _extract_unit_arc_halves(unit_octant)
    session = _RoundedBoxSession()
    face_map: dict[int, list[int]] = {}
    created_faces: list[int] = []
    outer_face_indices: list[int] = []
    inner_face_indices: list[int] = []

    for axis, side in sorted(kept_sides):
        src_face = box.side_to_face[(axis, side)]
        coord = (lo[axis] - r_out) if side == -1 else (hi[axis] + r_out)
        f_out = session.add_rect_plane_face(
            axis, side, coord, lo, hi, 1, f"outer_round:{model.physical_tags[src_face]}"
        )
        outer_face_indices.append(f_out)
        face_map.setdefault(src_face, []).append(f_out)

    edge_blends = _add_rounded_box_edge_blends(
        session, lo, hi, kept_sides, r_out, unit_arc_halves
    )
    corner_blends = _add_rounded_box_corner_blends(
        session, lo, hi, kept_sides, r_out, unit_octant
    )
    outer_face_indices.extend(edge_blends)
    outer_face_indices.extend(corner_blends)
    created_faces.extend(edge_blends)
    created_faces.extend(corner_blends)

    if not removed_indices:
        for axis in range(3):
            for side in (-1, 1):
                src_face = box.side_to_face[(axis, side)]
                coord = in_lo[axis] if side == -1 else in_hi[axis]
                f_in = session.add_rect_plane_face(
                    axis,
                    side,
                    coord,
                    in_lo,
                    in_hi,
                    1,
                    f"inner_cavity:{model.physical_tags[src_face]}",
                )
                inner_face_indices.append(f_in)
                face_map.setdefault(src_face, []).append(f_in)
        shell_faces: tuple[tuple[int, ...], ...] | None = (
            tuple(outer_face_indices),
            tuple(inner_face_indices),
        )
        shell_orients: tuple[tuple[int, ...], ...] | None = (
            (1,) * len(outer_face_indices),
            (-1,) * len(inner_face_indices),
        )
        solid_shells: tuple[tuple[int, ...], ...] | None = ((0, 1),)
    else:
        for axis, side in sorted(kept_sides):
            src_face = box.side_to_face[(axis, side)]
            coord = in_lo[axis] if side == -1 else in_hi[axis]
            f_in = session.add_rect_plane_face(
                axis,
                side,
                coord,
                in_lo,
                in_hi,
                -1,
                f"inner:{model.physical_tags[src_face]}",
            )
            face_map.setdefault(src_face, []).append(f_in)
        for r_face in sorted(removed_indices):
            created_faces.extend(
                _add_rounded_box_rim_face(
                    session,
                    model,
                    box,
                    r_face,
                    kept_sides,
                    r_out,
                    in_lo,
                    in_hi,
                    unit_arc_halves,
                )
            )
        shell_faces, shell_orients, solid_shells = _partition_connected_face_shells(
            session.builder
        )

    geom, patches, bounds, orients, tags, trims = session.builder.geometry(
        solid=True,
        shell_faces=shell_faces,
        shell_orientations=shell_orients,
        solid_shells=solid_shells,
    )
    published = assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=model.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )
    r_f = float(r_out)
    pos_bound = _iv_mul((r_f, r_f), (unit_rad_ub, unit_rad_ub))[1]
    jac_lb = _iv_mul(_iv_mul((r_f, r_f), (r_f, r_f)), (unit_jac_lb, unit_jac_lb))[0]
    return published, face_map, frozenset(created_faces), pos_bound, ang_ub, jac_lb


# ---------------------------------------------------------------------------
# Axisymmetric solid detection & shelling (cylinder, cone, sphere, torus)


@dataclass(frozen=True, slots=True)
class _CylinderConeInfo:
    base_center: np.ndarray
    axis: np.ndarray
    r_bottom: float
    r_top: float
    height: float
    wall_face: int
    bottom_face: int | None
    top_face: int | None


@dataclass(frozen=True, slots=True)
class _SphereInfo:
    center: np.ndarray
    axis: np.ndarray
    radius: float


@dataclass(frozen=True, slots=True)
class _TorusInfo:
    center: np.ndarray
    axis: np.ndarray
    major_radius: float
    minor_radius: float


def _quadric_witness_for_face(
    model: BRepModel, face: int, /
) -> RevolutionQuadricWitness | None:
    patch = model.patches[face]
    if not isinstance(patch, RevolutionSurface):
        return None
    bounds = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    return patch.exact_quadric_witness((float(bounds[0, 1]), float(bounds[1, 1])))


@dataclass(frozen=True, slots=True)
class _AxisymmetricWallSpec:
    face: int
    origin: np.ndarray
    axis: np.ndarray
    z_lo: float
    z_hi: float
    r_lo: float
    r_hi: float


def _classify_cylinder_or_cone_face(
    model: BRepModel, face: int, patch: object, /
) -> _AxisymmetricWallSpec | float | None:
    """Classify one face of a candidate cylinder/cone as a wall spec, cap z-coord, or None."""
    if len(model.geometry.face_loops[face]) != 1:
        return None
    if isinstance(patch, CylinderPatch):
        axis = np.asarray(patch.axis, dtype=np.float64)
        axis_len = float(binary64_norm(axis))
        axis_unit = axis / axis_len
        b = np.asarray(model.parameter_bounds[face], dtype=np.float64)
        if abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12:
            return None
        r = float(patch.radius)
        return _AxisymmetricWallSpec(
            face,
            np.asarray(patch.origin, dtype=np.float64),
            axis_unit,
            float(b[0, 1]) * axis_len,
            float(b[1, 1]) * axis_len,
            r,
            r,
        )
    if isinstance(patch, ConePatch):
        axis = np.asarray(patch.axis, dtype=np.float64)
        axis_len = float(binary64_norm(axis))
        axis_unit = axis / axis_len
        b = np.asarray(model.parameter_bounds[face], dtype=np.float64)
        if abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12:
            return None
        v_lo, v_hi = float(b[0, 1]), float(b[1, 1])
        slope = tan(float(patch.semi_angle))
        r_ref = float(patch.reference_radius)
        return _AxisymmetricWallSpec(
            face,
            np.asarray(patch.origin, dtype=np.float64),
            axis_unit,
            v_lo * axis_len,
            v_hi * axis_len,
            r_ref + v_lo * slope,
            r_ref + v_hi * slope,
        )
    if isinstance(patch, PlanePatch):
        return float("nan")
    if not isinstance(patch, RevolutionSurface):
        return None
    b = np.asarray(model.parameter_bounds[face], dtype=np.float64)
    if abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12:
        return None
    witness = _quadric_witness_for_face(model, face)
    if witness is None:
        return None
    if witness.family == "plane":
        if witness.axial_origin_exact is None or witness.origin_exact is None:
            return None
        return float(witness.axial_origin_exact)
    if witness.family not in ("cylinder", "cone"):
        return None
    if (
        witness.origin_exact is None
        or witness.axial_origin_exact is None
        or witness.axial_direction_exact is None
        or witness.radial_origin_exact is None
        or witness.radial_direction_exact is None
    ):
        return None
    origin = np.asarray(tuple(float(v) for v in witness.origin_exact), dtype=np.float64)
    axis = np.asarray(tuple(float(v) for v in witness.axis_exact), dtype=np.float64)
    axis = axis / float(binary64_norm(axis))
    t0, t1 = (float(v) for v in witness.profile_parameter_interval)
    a0, ad = float(witness.axial_origin_exact), float(witness.axial_direction_exact)
    r0, rd = float(witness.radial_origin_exact), float(witness.radial_direction_exact)
    za, zb = a0 + t0 * ad, a0 + t1 * ad
    ra, rb = r0 + t0 * rd, r0 + t1 * rd
    if za <= zb:
        return _AxisymmetricWallSpec(face, origin, axis, za, zb, ra, rb)
    return _AxisymmetricWallSpec(face, origin, axis, zb, za, rb, ra)


def _detect_cylinder_or_cone(model: BRepModel, /) -> _CylinderConeInfo | None:
    if len(model.patches) not in (2, 3):
        return None
    wall: _AxisymmetricWallSpec | None = None
    cap_planes: list[tuple[int, float]] = []

    for face, patch in enumerate(model.patches):
        item = _classify_cylinder_or_cone_face(model, face, patch)
        if item is None:
            return None
        if isinstance(item, _AxisymmetricWallSpec):
            if wall is not None:
                return None
            wall = item
        else:
            cap_planes.append((face, item))

    if (
        wall is None
        or not (wall.z_hi > wall.z_lo)
        or max(wall.r_lo, wall.r_hi) <= 0.0
        or min(wall.r_lo, wall.r_hi) < 0.0
    ):
        return None

    bottom_face: int | None = None
    top_face: int | None = None
    tol = 1.0e-9 * max(1.0, wall.z_hi - wall.z_lo)
    verts_f = np.asarray(model.geometry.vertex_points, dtype=np.float64)
    for face, z_val in cap_planes:
        patch = model.patches[face]
        if not isfinite(z_val):
            if not isinstance(patch, PlanePatch):
                return None
            n_raw = np.cross(
                np.asarray(patch.first_axis, dtype=np.float64),
                np.asarray(patch.second_axis, dtype=np.float64),
            )
            n_len = float(binary64_norm(n_raw))
            if n_len <= 1.0e-12:
                return None
            n_unit = n_raw / n_len
            if float(binary64_norm(np.cross(n_unit, wall.axis))) > 1.0e-9:
                return None
            rel = np.asarray(patch.origin, dtype=np.float64) - wall.origin
            z_val = float(np.dot(rel, wall.axis))
        elif isinstance(patch, RevolutionSurface):
            witness = _quadric_witness_for_face(model, face)
            if witness is None or witness.origin_exact is None:
                return None
            cap_axis = np.asarray(
                tuple(float(v) for v in witness.axis_exact), dtype=np.float64
            )
            cap_axis = cap_axis / float(binary64_norm(cap_axis))
            if float(binary64_norm(np.cross(cap_axis, wall.axis))) > 1.0e-9:
                return None
            # Re-project cap plane onto wall.origin / wall.axis frame.
            cap_orig = np.asarray(
                tuple(float(v) for v in witness.origin_exact), dtype=np.float64
            )
            cap_pt = cap_orig + z_val * cap_axis
            z_val = float(np.dot(cap_pt - wall.origin, wall.axis))
        # Verify every vertex incident to this cap lies at axial level z_val (rejects oblique caps).
        for loop in model.geometry.face_loops[face]:
            for ce in loop:
                e_idx = model.geometry.coedge_edges[ce]
                for vid in model.geometry.edge_vertices[e_idx]:
                    vz = float(np.dot(verts_f[vid] - wall.origin, wall.axis))
                    if abs(vz - z_val) > 1.0e-7 * max(1.0, wall.z_hi - wall.z_lo):
                        return None
        if abs(z_val - wall.z_lo) <= tol and bottom_face is None:
            bottom_face = face
        elif abs(z_val - wall.z_hi) <= tol and top_face is None:
            top_face = face
        else:
            return None

    # Every wall boundary vertex must lie at z_lo or z_hi (rejects oblique/non-planar trims on wall).
    for loop in model.geometry.face_loops[wall.face]:
        for ce in loop:
            e_idx = model.geometry.coedge_edges[ce]
            for vid in model.geometry.edge_vertices[e_idx]:
                vz = float(np.dot(verts_f[vid] - wall.origin, wall.axis))
                if abs(vz - wall.z_lo) > 1.0e-7 * max(1.0, wall.z_hi - wall.z_lo) and abs(
                    vz - wall.z_hi
                ) > 1.0e-7 * max(1.0, wall.z_hi - wall.z_lo):
                    return None

    return _CylinderConeInfo(
        base_center=wall.origin + wall.z_lo * wall.axis,
        axis=wall.axis,
        r_bottom=wall.r_lo,
        r_top=wall.r_hi,
        height=wall.z_hi - wall.z_lo,
        wall_face=wall.face,
        bottom_face=bottom_face,
        top_face=top_face,
    )


def _detect_sphere(model: BRepModel, /) -> _SphereInfo | None:
    if len(model.patches) != 1 or len(model.geometry.face_loops[0]) != 1:
        return None
    patch = model.patches[0]
    b = np.asarray(model.parameter_bounds[0], dtype=np.float64)
    if isinstance(patch, SpherePatch):
        if (
            abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12
            or abs((float(b[1, 1]) - float(b[0, 1])) - pi) > 1.0e-12
        ):
            return None
        axis = np.asarray(patch.axis, dtype=np.float64)
        return _SphereInfo(
            center=np.asarray(patch.center, dtype=np.float64),
            axis=axis / float(binary64_norm(axis)),
            radius=float(patch.radius),
        )
    if isinstance(patch, RevolutionSurface):
        if abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12:
            return None
        witness = patch.exact_sphere_revolution_witness()
        if witness is not None:
            center_e, radius_e, axis_e, _ = witness
            axis = np.asarray(tuple(float(v) for v in axis_e), dtype=np.float64)
            return _SphereInfo(
                center=np.asarray(tuple(float(v) for v in center_e), dtype=np.float64),
                axis=axis / float(binary64_norm(axis)),
                radius=float(radius_e),
            )
    return None


def _detect_torus(model: BRepModel, /) -> _TorusInfo | None:
    if len(model.patches) != 1 or len(model.geometry.face_loops[0]) != 1:
        return None
    patch = model.patches[0]
    b = np.asarray(model.parameter_bounds[0], dtype=np.float64)
    if isinstance(patch, TorusPatch):
        if (
            abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12
            or abs((float(b[1, 1]) - float(b[0, 1])) - _TWO_PI) > 1.0e-12
        ):
            return None
        axis = np.asarray(patch.axis, dtype=np.float64)
        return _TorusInfo(
            center=np.asarray(patch.center, dtype=np.float64),
            axis=axis / float(binary64_norm(axis)),
            major_radius=float(patch.major_radius),
            minor_radius=float(patch.minor_radius),
        )
    if isinstance(patch, RevolutionSurface) and isinstance(patch.curve, CircleCurve):
        if (
            abs((float(b[1, 0]) - float(b[0, 0])) - _TWO_PI) > 1.0e-12
            or abs((float(b[1, 1]) - float(b[0, 1])) - _TWO_PI) > 1.0e-12
        ):
            return None
        axis = np.asarray(patch.axis_direction, dtype=np.float64)
        axis = axis / float(binary64_norm(axis))
        origin = np.asarray(patch.axis_origin, dtype=np.float64)
        circle_center = np.asarray(patch.curve.center, dtype=np.float64)
        rel = circle_center - origin
        axial_proj = float(np.dot(rel, axis))
        center = origin + axial_proj * axis
        major = float(binary64_norm(circle_center - center))
        minor = float(patch.curve.radius)
        if 0.0 < minor < major:
            return _TorusInfo(
                center=center, axis=axis, major_radius=major, minor_radius=minor
            )
    return None


def _classify_revolved_shell_lineage(
    shelled: BRepModel,
    info: _CylinderConeInfo,
    *,
    has_bot: bool,
    has_top: bool,
    z_out_bot: float,
    z_in_bot: float,
    z_out_top: float,
    z_in_top: float,
) -> tuple[dict[int, list[int]], frozenset[int]]:
    """Classify each face of a revolved axisymmetric shell to source face or created rim/fillet."""
    fmap: dict[int, list[int]] = {info.wall_face: []}
    if has_bot and info.bottom_face is not None:
        fmap[info.bottom_face] = []
    if has_top and info.top_face is not None:
        fmap[info.top_face] = []
    created: list[int] = []
    tol = 1.0e-7 * max(1.0, info.height)

    for idx, patch in enumerate(shelled.patches):
        if isinstance(patch, (CylinderPatch, ConePatch)):
            fmap[info.wall_face].append(idx)
            continue
        if isinstance(patch, TorusPatch):
            created.append(idx)
            continue
        z_plane: float | None = None
        if isinstance(patch, PlanePatch):
            rel = np.asarray(patch.origin, dtype=np.float64) - info.base_center
            z_plane = float(np.dot(rel, info.axis))
        elif isinstance(patch, RevolutionSurface):
            wit = _quadric_witness_for_face(shelled, idx)
            if wit is not None and wit.family in ("cylinder", "cone"):
                fmap[info.wall_face].append(idx)
                continue
            if (
                wit is not None
                and wit.family == "plane"
                and wit.axial_origin_exact is not None
                and wit.origin_exact is not None
            ):
                p_orig = np.asarray(
                    tuple(float(v) for v in wit.origin_exact), dtype=np.float64
                )
                p_ax = np.asarray(
                    tuple(float(v) for v in wit.axis_exact), dtype=np.float64
                )
                p_ax = p_ax / float(binary64_norm(p_ax))
                pt = p_orig + float(wit.axial_origin_exact) * p_ax
                z_plane = float(np.dot(pt - info.base_center, info.axis))
            else:
                created.append(idx)
                continue
        if z_plane is None:
            created.append(idx)
            continue
        if (
            has_bot
            and info.bottom_face is not None
            and (abs(z_plane - z_out_bot) <= tol or abs(z_plane - z_in_bot) <= tol)
        ):
            fmap[info.bottom_face].append(idx)
        elif (
            has_top
            and info.top_face is not None
            and (abs(z_plane - z_out_top) <= tol or abs(z_plane - z_in_top) <= tol)
        ):
            fmap[info.top_face].append(idx)
        else:
            created.append(idx)
    return fmap, frozenset(created)


def _shell_cylinder_or_cone(
    model: BRepModel,
    info: _CylinderConeInfo,
    removed_indices: frozenset[int],
    face_thicknesses: Mapping[int, float],
    thickness: float,
    corner_mode: ShellCornerMode,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> tuple[
    BRepModel | None, dict[int, list[int]], frozenset[int], ShellThickenStatus, str
]:
    """Shell a cylinder, conical frustum, or true apex cone (0, 1, or 2 removed caps)."""
    del thickness
    if info.wall_face in removed_indices:
        return (
            None,
            {},
            frozenset(),
            "unresolved",
            "Removing the lateral cylindrical/conical wall leaves no connected shell.",
        )
    t_wall = face_thicknesses[info.wall_face]
    has_bot = info.bottom_face is not None and info.bottom_face not in removed_indices
    has_top = info.top_face is not None and info.top_face not in removed_indices
    t_bot = (
        face_thicknesses[info.bottom_face]
        if has_bot and info.bottom_face is not None
        else 0.0
    )
    t_top = (
        face_thicknesses[info.top_face] if has_top and info.top_face is not None else 0.0
    )

    dr = info.r_top - info.r_bottom
    is_cylinder = abs(dr) <= 1.0e-12 * max(1.0, info.r_bottom, info.r_top)
    is_top_apex = info.top_face is None and abs(info.r_top) <= 1.0e-12
    is_bot_apex = info.bottom_face is None and abs(info.r_bottom) <= 1.0e-12
    slant_len = sqrt(dr * dr + info.height * info.height)
    radial_scale = slant_len / info.height

    use_round = corner_mode == "round" and direction in ("outward", "symmetric")
    if use_round and (has_bot or has_top or is_top_apex or is_bot_apex):
        kept_vals = {t_wall}
        if has_bot:
            kept_vals.add(t_bot)
        if has_top:
            kept_vals.add(t_top)
        if len(kept_vals) > 1:
            return (
                None,
                {},
                frozenset(),
                "unsupported",
                "corner_mode='round' requires uniform wall thickness across rounded corners.",
            )
        if not is_cylinder:
            return (
                None,
                {},
                frozenset(),
                "unsupported",
                "corner_mode='round' outward/symmetric shelling on conical solids is not supported.",
            )

    w_lo, w_hi = _signed_offset_bounds(t_wall, direction)
    b_lo, b_hi = _signed_offset_bounds(t_bot, direction) if has_bot else (0.0, 0.0)
    u_lo, u_hi = _signed_offset_bounds(t_top, direction) if has_top else (0.0, 0.0)

    def radius_on_wall(z: float, normal_shift: float) -> float:
        base_r = info.r_bottom + (dr / info.height) * z
        return base_r + normal_shift * radial_scale

    # Outer and inner axial bounds; true apex cones extend/recess along the axis without truncation.
    if is_bot_apex:
        z_out_bot = -w_hi * slant_len / info.r_top
        z_in_bot = -w_lo * slant_len / info.r_top
        r_out_bot = 0.0
        r_in_bot = 0.0
    else:
        z_out_bot = -b_hi
        z_in_bot = -b_lo
        r_out_bot = radius_on_wall(z_out_bot, w_hi)
        r_in_bot = radius_on_wall(z_in_bot, w_lo)

    if is_top_apex:
        z_out_top = info.height + w_hi * slant_len / info.r_bottom
        z_in_top = info.height + w_lo * slant_len / info.r_bottom
        r_out_top = 0.0
        r_in_top = 0.0
    else:
        z_out_top = info.height + u_hi
        z_in_top = info.height + u_lo
        r_out_top = radius_on_wall(z_out_top, w_hi)
        r_in_top = radius_on_wall(z_in_top, w_lo)

    if not (z_in_top > z_in_bot):
        return (
            None,
            {},
            frozenset(),
            "unresolved",
            f"Axial wall thickness ({t_bot + t_top:g}) meets or exceeds height ({info.height:g}).",
        )

    min_in_r = min(r_in_bot, r_in_top)
    max_in_r = max(r_in_bot, r_in_top)
    if min_in_r < -1.0e-12 or max_in_r <= 0.0:
        return (
            None,
            {},
            frozenset(),
            "unresolved",
            f"Radial wall thickness ({t_wall:g}) causes inner wall to collapse past the axis.",
        )
    r_in_bot = max(0.0, r_in_bot)
    r_in_top = max(0.0, r_in_top)
    if min(r_out_bot, r_out_top) < -1.0e-12 or max(r_out_bot, r_out_top) <= 0.0:
        return (
            None,
            {},
            frozenset(),
            "unresolved",
            "Outer cylindrical/conical wall radius collapsed.",
        )
    r_out_bot = max(0.0, r_out_bot)
    r_out_top = max(0.0, r_out_top)
    if not (r_in_bot < r_out_bot or r_in_top < r_out_top):
        return (
            None,
            {},
            frozenset(),
            "unresolved",
            "Inner wall radius does not stay strictly inside outer wall.",
        )

    plane = _axial_plane(info.base_center, info.axis)
    assembly = model.geometry.assembly_graph

    # Case 1: Zero removed faces -> watertight 2-shell closed cavity solid!
    if not removed_indices:

        def _revolved_frustum(
            rb: float,
            rt: float,
            zb: float,
            zt: float,
            tag_id: str,
            rounded_r: float = 0.0,
        ) -> BRepModel:
            if rounded_r > 0.0 and is_cylinder:
                r_base = info.r_bottom
                pts_r = (
                    (0.0, -rounded_r),
                    (r_base, -rounded_r),
                    (r_base + rounded_r, 0.0),
                    (r_base + rounded_r, info.height),
                    (r_base, info.height + rounded_r),
                    (0.0, info.height + rounded_r),
                )
                segs_r: tuple[ProfileSegment, ...] = (
                    ProfileLine(),
                    ProfileArc((r_base, 0.0), counterclockwise=True),
                    ProfileLine(),
                    ProfileArc((r_base, info.height), counterclockwise=True),
                    ProfileLine(),
                    ProfileLine(),
                )
                prof = PlanarProfile(plane, ProfileLoop(pts_r, segs_r))
            else:
                raw_pts = [(0.0, zb), (rb, zb), (rt, zt), (0.0, zt)]
                uniq = [pt for idx, pt in enumerate(raw_pts) if pt not in raw_pts[:idx]]
                prof = PlanarProfile(
                    plane, ProfileLoop.polygon(np.asarray(uniq, dtype=np.float64))
                )
            return brep_revolution(
                prof,
                (0.0, 0.0),
                (0.0, 1.0),
                coordinate_contract=model.coordinate_contract,
                source_id=tag_id,
            )

        outer_model = (
            model
            if direction == "inward"
            else _revolved_frustum(
                r_out_bot,
                r_out_top,
                z_out_bot,
                z_out_top,
                f"{source_id}-outer",
                rounded_r=w_hi if use_round else 0.0,
            )
        )
        inner_model = (
            model
            if direction == "outward"
            else _revolved_frustum(
                r_in_bot, r_in_top, z_in_bot, z_in_top, f"{source_id}-inner"
            )
        )
        merged = _merge_two_shell_solid(
            outer_model,
            inner_model,
            source_id=source_id,
            tessellation=tessellation,
            assembly_graph=assembly,
        )
        fmap, created = _classify_revolved_shell_lineage(
            merged,
            info,
            has_bot=has_bot,
            has_top=has_top,
            z_out_bot=z_out_bot,
            z_in_bot=z_in_bot,
            z_out_top=z_out_top,
            z_in_top=z_in_top,
        )
        return merged, fmap, created, "certified", ""

    # Case 2: Open cup (1 cap kept), open-bottom true cone, or open pipe (0 caps kept)!
    loop_out: ProfileLoop
    if not has_bot and not has_top and not is_top_apex and not is_bot_apex:
        if r_in_bot <= 0.0 or r_in_top <= 0.0:
            return (
                None,
                {},
                frozenset(),
                "unresolved",
                f"Wall thickness ({t_wall:g}) collapses open pipe inner radius to non-positive.",
            )
        corners = (
            (r_in_bot, z_out_bot),
            (r_out_bot, z_out_bot),
            (r_out_top, z_out_top),
            (r_in_top, z_in_top),
        )
        loop_out = ProfileLoop.polygon(np.asarray(corners, dtype=np.float64))
    elif not has_bot and is_top_apex:
        # True apex cone with bottom cap removed -> hollow cone terminating at sharp inner/outer apices!
        if r_in_bot <= 0.0:
            return (
                None,
                {},
                frozenset(),
                "unresolved",
                f"Wall thickness ({t_wall:g}) collapses open-bottom cone inner radius to non-positive.",
            )
        corners = (
            (0.0, z_in_top),
            (r_in_bot, z_out_bot),
            (r_out_bot, z_out_bot),
            (0.0, z_out_top),
        )
        loop_out = ProfileLoop.polygon(np.asarray(corners, dtype=np.float64))
    elif not has_top and is_bot_apex:
        # Inverted true apex cone with top cap removed.
        if r_in_top <= 0.0:
            return (
                None,
                {},
                frozenset(),
                "unresolved",
                f"Wall thickness ({t_wall:g}) collapses open-top cone inner radius to non-positive.",
            )
        corners = (
            (0.0, z_out_bot),
            (r_out_top, z_out_top),
            (r_in_top, z_out_top),
            (0.0, z_in_bot),
        )
        loop_out = ProfileLoop.polygon(np.asarray(corners, dtype=np.float64))
    elif has_bot and not has_top:
        if r_in_top <= 0.0:
            return (
                None,
                {},
                frozenset(),
                "unresolved",
                f"Wall thickness ({t_wall:g}) collapses top opening radius to non-positive.",
            )
        if use_round and w_hi > 0.0:
            r_base = info.r_bottom
            pts_c = (
                (0.0, z_out_bot),
                (r_base, z_out_bot),
                (r_out_bot, 0.0),
                (r_out_top, z_out_top),
                (r_in_top, z_out_top),
                (r_in_bot, z_in_bot),
                (0.0, z_in_bot),
            )
            segs_c: tuple[ProfileSegment, ...] = (
                ProfileLine(),
                ProfileArc((r_base, 0.0), counterclockwise=True),
                ProfileLine(),
                ProfileLine(),
                ProfileLine(),
                ProfileLine(),
                ProfileLine(),
            )
            loop_out = ProfileLoop(pts_c, segs_c)
        else:
            raw_corners = [
                (0.0, z_out_bot),
                (r_out_bot, z_out_bot),
                (r_out_top, z_out_top),
                (r_in_top, z_out_top),
                (r_in_bot, z_in_bot),
                (0.0, z_in_bot),
            ]
            corners = tuple(
                pt for idx, pt in enumerate(raw_corners) if pt not in raw_corners[:idx]
            )
            loop_out = ProfileLoop.polygon(np.asarray(corners, dtype=np.float64))
    else:
        if r_in_bot <= 0.0:
            return (
                None,
                {},
                frozenset(),
                "unresolved",
                f"Wall thickness ({t_wall:g}) collapses bottom opening radius to non-positive.",
            )
        if use_round and w_hi > 0.0:
            r_base = info.r_top
            pts_c = (
                (0.0, z_in_top),
                (r_in_top, z_in_top),
                (r_in_bot, z_out_bot),
                (r_out_bot, z_out_bot),
                (r_out_top, info.height),
                (r_base, z_out_top),
                (0.0, z_out_top),
            )
            segs_c = (
                ProfileLine(),
                ProfileLine(),
                ProfileLine(),
                ProfileLine(),
                ProfileArc((r_base, info.height), counterclockwise=True),
                ProfileLine(),
                ProfileLine(),
            )
            loop_out = ProfileLoop(pts_c, segs_c)
        else:
            raw_corners = [
                (0.0, z_in_top),
                (r_in_top, z_in_top),
                (r_in_bot, z_out_bot),
                (r_out_bot, z_out_bot),
                (r_out_top, z_out_top),
                (0.0, z_out_top),
            ]
            corners = tuple(
                pt for idx, pt in enumerate(raw_corners) if pt not in raw_corners[:idx]
            )
            loop_out = ProfileLoop.polygon(np.asarray(corners, dtype=np.float64))

    profile = PlanarProfile(plane, loop_out)
    shelled = brep_revolution(
        profile,
        (0.0, 0.0),
        (0.0, 1.0),
        coordinate_contract=model.coordinate_contract,
        tessellation=None
        if not _assembly_is_default_identity(assembly)
        else tessellation,
        source_id=source_id,
    )
    attached = _attach_assembly_graph(
        shelled, assembly, source_id=source_id, tessellation=tessellation
    )
    if attached is None:
        return (
            None,
            {},
            frozenset(),
            "unsupported",
            "Unable to preserve source assembly graph on shelled axisymmetric solid.",
        )
    fmap, created = _classify_revolved_shell_lineage(
        attached,
        info,
        has_bot=has_bot,
        has_top=has_top,
        z_out_bot=z_out_bot,
        z_in_bot=z_in_bot,
        z_out_top=z_out_top,
        z_in_top=z_in_top,
    )
    return attached, fmap, created, "certified", ""


def _shell_sphere(
    model: BRepModel,
    info: _SphereInfo,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> tuple[BRepModel | None, dict[int, list[int]], str]:
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_in = info.radius + d_lo
    r_out = info.radius + d_hi
    if r_in <= 0.0:
        return (
            None,
            {},
            f"Sphere wall thickness ({thickness:g}) meets or exceeds radius ({info.radius:g}).",
        )
    outer_m = (
        model
        if direction == "inward"
        else brep_sphere(
            r_out,
            center=info.center,
            axis=info.axis,
            coordinate_contract=model.coordinate_contract,
            source_id=f"{source_id}-outer",
        )
    )
    inner_m = (
        model
        if direction == "outward"
        else brep_sphere(
            r_in,
            center=info.center,
            axis=info.axis,
            coordinate_contract=model.coordinate_contract,
            source_id=f"{source_id}-inner",
        )
    )
    merged = _merge_two_shell_solid(
        outer_m,
        inner_m,
        source_id=source_id,
        tessellation=tessellation,
        assembly_graph=model.geometry.assembly_graph,
    )
    return merged, {0: [0, 1]}, ""


def _shell_torus(
    model: BRepModel,
    info: _TorusInfo,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> tuple[BRepModel | None, dict[int, list[int]], str]:
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_in = info.minor_radius + d_lo
    r_out = info.minor_radius + d_hi
    if r_in <= 0.0:
        return (
            None,
            {},
            f"Torus wall thickness ({thickness:g}) collapses inner tube radius ({info.minor_radius:g}).",
        )
    if r_out >= info.major_radius:
        return (
            None,
            {},
            f"Outward torus offset ({r_out:g}) meets or exceeds major radius ({info.major_radius:g}).",
        )
    outer_m = (
        model
        if direction == "inward"
        else brep_torus(
            info.major_radius,
            r_out,
            center=info.center,
            axis=info.axis,
            coordinate_contract=model.coordinate_contract,
            source_id=f"{source_id}-outer",
        )
    )
    inner_m = (
        model
        if direction == "outward"
        else brep_torus(
            info.major_radius,
            r_in,
            center=info.center,
            axis=info.axis,
            coordinate_contract=model.coordinate_contract,
            source_id=f"{source_id}-inner",
        )
    )
    merged = _merge_two_shell_solid(
        outer_m,
        inner_m,
        source_id=source_id,
        tessellation=tessellation,
        assembly_graph=model.geometry.assembly_graph,
    )
    return merged, {0: [0, 1]}, ""


# ---------------------------------------------------------------------------
# Public API 1: brep_shell


def _parse_shell_inputs(
    model: BRepModel,
    removed_faces: Sequence[BRepEntityId],
    thickness: float,
    per_face_thickness: Mapping[BRepEntityId, float] | None,
    corner_mode: ShellCornerMode,
    direction: ShellDirection,
    source_id: str,
    /,
) -> tuple[
    tuple[BRepEntityId, ...],
    frozenset[int],
    float,
    dict[int, float],
    ShellCornerMode,
    ShellDirection,
    str | None,
]:
    parsed_corner = parse(corner_mode, ShellCornerMode, "shell.corner_mode")
    parsed_direction = parse(direction, ShellDirection, "shell.direction")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("brep_shell.source_id must be a non-empty string.")
    thickness_ = _validate_finite_real(thickness, "brep_shell.thickness")
    removed = tuple(removed_faces)
    if any(not isinstance(face, BRepEntityId) for face in removed):
        raise TypeError("brep_shell.removed_faces must contain only BRepEntityId values.")
    if len(set(removed)) != len(removed):
        raise ValueError("brep_shell.removed_faces must not contain duplicate face IDs.")
    source_face_ids = model.face_ids
    face_id_to_index = {fid: idx for idx, fid in enumerate(source_face_ids)}
    removed_indices_list: list[int] = []
    for fid in removed:
        idx = face_id_to_index.get(fid)
        if idx is None:
            raise ValueError(
                f"brep_shell.removed_faces references foreign face identity {fid!r}."
            )
        removed_indices_list.append(idx)
    removed_indices = frozenset(removed_indices_list)

    if per_face_thickness is not None and not isinstance(per_face_thickness, Mapping):
        raise TypeError(
            "brep_shell.per_face_thickness must be a Mapping[BRepEntityId, float] or None."
        )
    override_by_idx: dict[int, float] = {}
    if per_face_thickness is not None:
        for fid, val in per_face_thickness.items():
            if not isinstance(fid, BRepEntityId):
                raise TypeError(
                    "brep_shell.per_face_thickness keys must be BRepEntityId values."
                )
            idx = face_id_to_index.get(fid)
            if idx is None:
                raise ValueError(
                    f"brep_shell.per_face_thickness references foreign face identity {fid!r}."
                )
            override_by_idx[idx] = _validate_finite_real(
                val, f"brep_shell.per_face_thickness[{fid.index}]"
            )

    refusal_reason: str | None = None
    if thickness_ <= 0.0:
        refusal_reason = (
            f"brep_shell requires positive finite wall thickness; got {thickness_!r}."
        )
    elif len(removed_indices) >= len(model.patches):
        refusal_reason = "brep_shell cannot remove every face of the source solid."
    face_thicknesses: dict[int, float] = {}
    for idx in range(len(model.patches)):
        if idx in removed_indices:
            continue
        t_f = override_by_idx.get(idx, thickness_)
        if t_f <= 0.0 and refusal_reason is None:
            refusal_reason = (
                f"brep_shell requires positive thickness on kept face {idx}; got {t_f!r}."
            )
        face_thicknesses[idx] = t_f
    return (
        removed,
        removed_indices,
        thickness_,
        face_thicknesses,
        parsed_corner,
        parsed_direction,
        refusal_reason,
    )


def _shell_planar_solid(
    model: BRepModel,
    carriers: tuple[PlanePatch, ...],
    planes: tuple[_Plane, ...],
    removed: tuple[BRepEntityId, ...],
    removed_indices: frozenset[int],
    face_thicknesses: Mapping[int, float],
    thickness: float,
    corner_mode: ShellCornerMode,
    direction: ShellDirection,
    approximation: CertifiedApproximationPolicy | None,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepShellResult:
    # Check edge convexity certifications on planar source.
    classifications = brep_edge_classification(model, model.geometry)
    if any(rec.status not in ("convex", "concave") for rec in classifications):
        return _shell_refusal(
            model,
            removed,
            thickness,
            corner_mode,
            "unresolved",
            "Planar solid edges lack certified convexity classification.",
        )

    # Certified polynomial Bezier rounded outward / symmetric box shelling.
    box_info = _detect_axis_aligned_box(model, planes)
    if corner_mode == "round" and direction in ("outward", "symmetric"):
        if box_info is None:
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unsupported",
                "corner_mode='round' outward shelling is supported on axis-aligned boxes.",
            )
        if approximation is not None and approximation.mode == "exact_only":
            refusal_ev = CertifiedApproximationEvidence(
                status="refused",
                operation="brep_shell",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=approximation.policy_id,
                position_bound=0.0,
                angular_bound=0.0,
                regularity_certified=False,
                reason="Policy mode 'exact_only' refuses polynomial rounded-corner box approximation.",
            )
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unsupported",
                refusal_ev.reason,
                evidence=refusal_ev,
            )
        kept_vals = set(face_thicknesses.values())
        if len(kept_vals) > 1:
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unsupported",
                "corner_mode='round' requires uniform wall thickness across rounded corners.",
            )
        t_uniform = next(iter(kept_vals))
        # Check non-collapse of inner cavity for symmetric mode.
        if direction == "symmetric":
            half = Fraction.from_float(0.5 * t_uniform)
            for ax in range(3):
                span = box_info.upper[ax] - box_info.lower[ax]
                inward_sum = (
                    half
                    if (ax, -1) in box_info.side_to_face
                    and box_info.side_to_face[(ax, -1)] not in removed_indices
                    else _ZERO
                ) + (
                    half
                    if (ax, 1) in box_info.side_to_face
                    and box_info.side_to_face[(ax, 1)] not in removed_indices
                    else _ZERO
                )
                if inward_sum >= span:
                    return _shell_refusal(
                        model,
                        removed,
                        thickness,
                        corner_mode,
                        "unresolved",
                        f"Symmetric rounded shell thickness ({t_uniform:g}) collapses box axis {ax} span ({float(span):g}).",
                    )
        _, d_hi_f = _signed_offset_bounds(t_uniform, direction)
        max_deg = (
            6 if approximation is None else min(10, max(2, approximation.max_degree))
        )
        start_deg = min(6, max_deg)
        chosen_deg = start_deg
        if approximation is not None:
            for cand_deg in range(start_deg, max_deg + 1):
                _, u_rad, u_ang, u_jac = _equiangular_unit_octant_certified(cand_deg)
                p_b = _iv_mul((d_hi_f, d_hi_f), (u_rad, u_rad))[1]
                chosen_deg = cand_deg
                if (
                    u_jac > 0.0
                    and p_b <= approximation.position_tolerance
                    and (
                        approximation.required_continuity == "G0"
                        or u_ang <= approximation.angular_tolerance
                    )
                ):
                    break
        assembly = model.geometry.assembly_graph
        try:
            (
                published_raw,
                fmap,
                created_faces,
                pos_bound,
                ang_bound,
                jac_lb,
            ) = _shell_box_rounded(
                model,
                box_info,
                removed_indices,
                t_uniform,
                direction,
                degree=chosen_deg,
                source_id=source_id,
                tessellation=(
                    None if not _assembly_is_default_identity(assembly) else tessellation
                ),
            )
        except ValueError as err:
            return _shell_refusal(
                model, removed, thickness, corner_mode, "unresolved", str(err)
            )
        policy_id = (
            _EXACT_SHELL_POLICY_ID if approximation is None else approximation.policy_id
        )
        if jac_lb <= 0.0:
            ev_fail = CertifiedApproximationEvidence(
                status="unresolved",
                operation="brep_shell",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=policy_id,
                position_bound=pos_bound,
                angular_bound=ang_bound,
                minimum_jacobian_lower_bound=0.0,
                regularity_certified=False,
                non_self_intersection_certified=False,
                reason="Rounded box Bezier octant failed regularity certification.",
            )
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unresolved",
                ev_fail.reason,
                evidence=ev_fail,
            )
        published = _attach_assembly_graph(
            published_raw, assembly, source_id=source_id, tessellation=tessellation
        )
        if published is None:
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unsupported",
                "Rounded shelling split a custom-assembly solid into multiple disconnected components.",
            )
        ev = CertifiedApproximationEvidence(
            status="certified",
            operation="brep_shell",
            source_revisions=(model.source_revision,),
            target_revision=published.source_revision,
            policy_id=policy_id,
            position_bound=pos_bound,
            angular_bound=ang_bound,
            minimum_jacobian_lower_bound=jac_lb,
            regularity_certified=True,
            non_self_intersection_certified=True,
            differentiable_fixed_topology=True,
            reason=(
                f"certified degree-{chosen_deg} polynomial Bezier rounded-corner planar shell "
                f"(radial_bound={pos_bound:.3e}, angular_bound={ang_bound:.3e})"
            ),
        )
        if approximation is not None and not ev.within_policy(approximation):
            ev_unres = CertifiedApproximationEvidence(
                status="unresolved",
                operation="brep_shell",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=approximation.policy_id,
                position_bound=pos_bound,
                angular_bound=ang_bound,
                minimum_jacobian_lower_bound=jac_lb,
                regularity_certified=True,
                non_self_intersection_certified=True,
                reason=(
                    f"Degree-{chosen_deg} polynomial rounded-corner box approximation "
                    f"(position_bound={pos_bound:.3e}, angular_bound={ang_bound:.3e}) "
                    "does not satisfy the requested CertifiedApproximationPolicy."
                ),
            )
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unresolved",
                ev_unres.reason,
                evidence=ev_unres,
            )
        graph = _build_association_graph(
            model,
            published,
            operation="shell",
            face_map=fmap,
            include_solid_pair=True,
            deleted_source_faces=removed_indices,
            created_target_faces=created_faces,
        )
        return BRepShellResult(
            status="certified",
            reason=ev.reason,
            source_model_id=model.source_revision,
            removed_faces=removed,
            thickness=thickness,
            corner_mode=corner_mode,
            model=published,
            evidence=ev,
            association_graph=graph,
        )

    # Sharp intersection planar shelling (handles inward, outward, symmetric, per-face thickness!).
    n_faces = len(carriers)
    zero_deltas = (_ZERO,) * n_faces
    outer_deltas_list: list[Fraction] = []
    inner_deltas_list: list[Fraction] = []
    for f in range(n_faces):
        if f in removed_indices:
            outer_deltas_list.append(_ZERO)
            inner_deltas_list.append(_ZERO)
        else:
            d_lo, d_hi = _signed_offset_bounds(face_thicknesses[f], direction)
            outer_deltas_list.append(Fraction.from_float(d_hi))
            inner_deltas_list.append(Fraction.from_float(d_lo))
    outer_deltas = tuple(outer_deltas_list)
    inner_deltas = tuple(inner_deltas_list)

    try:
        zero_verts = _solve_variable_planar_vertices(model.geometry, planes, zero_deltas)
        outer_verts = (
            zero_verts
            if outer_deltas == zero_deltas
            else _solve_variable_planar_vertices(model.geometry, planes, outer_deltas)
        )
        inner_verts = (
            zero_verts
            if inner_deltas == zero_deltas
            else _solve_variable_planar_vertices(model.geometry, planes, inner_deltas)
        )
    except ValueError as err:
        return _shell_refusal(
            model, removed, thickness, corner_mode, "unresolved", str(err)
        )

    if outer_deltas != zero_deltas:
        outer_err = _certify_variable_planar_motion(
            model, planes, zero_verts, outer_verts, outer_deltas
        )
        if outer_err is not None:
            return _shell_refusal(
                model, removed, thickness, corner_mode, "unresolved", outer_err
            )
    if inner_deltas != zero_deltas:
        inner_err = _certify_variable_planar_motion(
            model, planes, zero_verts, inner_verts, inner_deltas
        )
        if inner_err is not None:
            return _shell_refusal(
                model, removed, thickness, corner_mode, "unresolved", inner_err
            )

    assembly = model.geometry.assembly_graph
    created_faces_pl: frozenset[int] = frozenset()
    edge_map_pl: dict[int, list[int]] | None = None
    deleted_edges_pl: frozenset[int] = frozenset()
    created_edges_pl: frozenset[int] = frozenset()
    vertex_map_pl: dict[int, list[int]] | None = None
    deleted_vertices_pl: frozenset[int] = frozenset()
    if not removed_indices:
        outer_model = (
            model
            if outer_deltas == zero_deltas
            else _assemble_planar_offset_solid(
                model,
                carriers,
                outer_verts,
                source_id=f"{source_id}-outer",
                tessellation=None,
            )
        )
        inner_model = (
            model
            if inner_deltas == zero_deltas
            else _assemble_planar_offset_solid(
                model,
                carriers,
                inner_verts,
                source_id=f"{source_id}-inner",
                tessellation=None,
            )
        )
        published = _merge_two_shell_solid(
            outer_model,
            inner_model,
            source_id=source_id,
            tessellation=tessellation,
            assembly_graph=assembly,
        )
        ne_o = len(outer_model.geometry.edge_vertices)
        nv_o = outer_model.geometry.topology.num_vertices
        fmap = {i: [i, i + n_faces] for i in range(n_faces)}
        edge_map_pl = {i: [i, i + ne_o] for i in range(ne_o)}
        vertex_map_pl = {i: [i, i + nv_o] for i in range(nv_o)}
    else:
        try:
            (
                published_raw,
                fmap,
                created_faces_pl,
                edge_map_pl,
                deleted_edges_pl,
                created_edges_pl,
                vertex_map_pl,
                deleted_vertices_pl,
            ) = _assemble_planar_shelled_solid(
                model,
                carriers,
                outer_verts,
                inner_verts,
                removed_indices,
                source_id=source_id,
                tessellation=(
                    None if not _assembly_is_default_identity(assembly) else tessellation
                ),
            )
        except ValueError as err:
            return _shell_refusal(
                model, removed, thickness, corner_mode, "unresolved", str(err)
            )
        attached = _attach_assembly_graph(
            published_raw, assembly, source_id=source_id, tessellation=tessellation
        )
        if attached is None:
            return _shell_refusal(
                model,
                removed,
                thickness,
                corner_mode,
                "unsupported",
                "Planar shelling split a custom-assembly solid into multiple disconnected components.",
            )
        published = attached

    graph = _build_association_graph(
        model,
        published,
        operation="shell",
        face_map=fmap,
        include_solid_pair=True,
        deleted_source_faces=removed_indices,
        created_target_faces=created_faces_pl,
        edge_map=edge_map_pl,
        vertex_map=vertex_map_pl,
        deleted_source_edges=deleted_edges_pl,
        created_target_edges=created_edges_pl,
        deleted_source_vertices=deleted_vertices_pl,
    )
    return BRepShellResult(
        status="certified",
        reason="certified exact rational planar shell",
        source_model_id=model.source_revision,
        removed_faces=removed,
        thickness=thickness,
        corner_mode=corner_mode,
        model=published,
        evidence=None,
        association_graph=graph,
    )


@checked
def brep_shell(
    model: BRepModel,
    /,
    *,
    removed_faces: Sequence[BRepEntityId] = (),
    thickness: float,
    per_face_thickness: Mapping[BRepEntityId, float] | None = None,
    corner_mode: ShellCornerMode = "intersection",
    direction: ShellDirection = "inward",
    approximation: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-shell",
) -> BRepShellResult:
    """Hollow a closed solid into a thin-walled shell with exact or certified wall thickness."""
    (
        removed,
        removed_indices,
        thickness_,
        face_thicknesses,
        corner_mode_,
        direction_,
        refusal_reason,
    ) = _parse_shell_inputs(
        model,
        removed_faces,
        thickness,
        per_face_thickness,
        corner_mode,
        direction,
        source_id,
    )
    if refusal_reason is not None:
        return _shell_refusal(
            model, removed, thickness_, corner_mode_, "unresolved", refusal_reason
        )
    if model.topology.num_solids != 1 or not model.patches:
        return _shell_refusal(
            model,
            removed,
            thickness_,
            corner_mode_,
            "unsupported",
            "brep_shell requires a single closed solid BRepModel; use brep_thicken for open sheets.",
        )
    asm_err = _verify_shell_assembly_and_shells(model)
    if asm_err is not None:
        return _shell_refusal(
            model, removed, thickness_, corner_mode_, "unsupported", asm_err
        )

    planar_data = _extract_planar_planes(model)
    if planar_data is not None:
        carriers, planes = planar_data
        return _shell_planar_solid(
            model,
            carriers,
            planes,
            removed,
            removed_indices,
            face_thicknesses,
            thickness_,
            corner_mode_,
            direction_,
            approximation,
            source_id=source_id,
            tessellation=tessellation,
        )

    cyl_cone = _detect_cylinder_or_cone(model)
    if cyl_cone is not None:
        published, fmap, created_cc, cc_status, err = _shell_cylinder_or_cone(
            model,
            cyl_cone,
            removed_indices,
            face_thicknesses,
            thickness_,
            corner_mode_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
        if published is None:
            return _shell_refusal(
                model, removed, thickness_, corner_mode_, cc_status, err
            )
        graph = _build_association_graph(
            model,
            published,
            operation="shell",
            face_map=fmap,
            include_solid_pair=True,
            deleted_source_faces=removed_indices,
            created_target_faces=created_cc,
        )
        return BRepShellResult(
            status="certified",
            reason="certified exact analytic axisymmetric shell",
            source_model_id=model.source_revision,
            removed_faces=removed,
            thickness=thickness_,
            corner_mode=corner_mode_,
            model=published,
            evidence=None,
            association_graph=graph,
        )

    sphere_info = _detect_sphere(model)
    if sphere_info is not None:
        published, fmap, err = _shell_sphere(
            model,
            sphere_info,
            face_thicknesses[0],
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
        if published is None:
            return _shell_refusal(
                model, removed, thickness_, corner_mode_, "unresolved", err
            )
        ne_o = len(model.geometry.edge_vertices)
        nv_o = model.geometry.topology.num_vertices
        edge_map_s = (
            {i: [i, i + ne_o] for i in range(ne_o)}
            if len(published.geometry.edge_vertices) == 2 * ne_o
            else None
        )
        vert_map_s = (
            {i: [i, i + nv_o] for i in range(nv_o)}
            if published.geometry.topology.num_vertices == 2 * nv_o
            else None
        )
        graph = _build_association_graph(
            model,
            published,
            operation="shell",
            face_map=fmap,
            include_solid_pair=True,
            edge_map=edge_map_s,
            vertex_map=vert_map_s,
        )
        return BRepShellResult(
            status="certified",
            reason="certified exact hollow spherical shell",
            source_model_id=model.source_revision,
            removed_faces=removed,
            thickness=thickness_,
            corner_mode=corner_mode_,
            model=published,
            evidence=None,
            association_graph=graph,
        )

    torus_info = _detect_torus(model)
    if torus_info is not None:
        published, fmap, err = _shell_torus(
            model,
            torus_info,
            face_thicknesses[0],
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
        if published is None:
            return _shell_refusal(
                model, removed, thickness_, corner_mode_, "unresolved", err
            )
        ne_o = len(model.geometry.edge_vertices)
        nv_o = model.geometry.topology.num_vertices
        edge_map_t = (
            {i: [i, i + ne_o] for i in range(ne_o)}
            if len(published.geometry.edge_vertices) == 2 * ne_o
            else None
        )
        vert_map_t = (
            {i: [i, i + nv_o] for i in range(nv_o)}
            if published.geometry.topology.num_vertices == 2 * nv_o
            else None
        )
        graph = _build_association_graph(
            model,
            published,
            operation="shell",
            face_map=fmap,
            include_solid_pair=True,
            edge_map=edge_map_t,
            vertex_map=vert_map_t,
        )
        return BRepShellResult(
            status="certified",
            reason="certified exact hollow toroidal shell",
            source_model_id=model.source_revision,
            removed_faces=removed,
            thickness=thickness_,
            corner_mode=corner_mode_,
            model=published,
            evidence=None,
            association_graph=graph,
        )

    return _shell_refusal(
        model,
        removed,
        thickness_,
        corner_mode_,
        "unsupported",
        "brep_shell supports planar polyhedral solids, cylinders, cones, spheres, and tori.",
    )


# ---------------------------------------------------------------------------
# Open-sheet thickening: planar & analytic curved sheets


def _trim_bspline_curve_1d(curve: BSplineCurve, t0: float, t1: float, /) -> BSplineCurve:
    """Trim a 2D BSplineCurve to exact sub-range [t0, t1] via Boehm knot insertion."""
    knots_orig = tuple(_exact_scalar_fraction(k) for k in curve.exact_knots)
    dom_lo, dom_hi = knots_orig[curve.degree], knots_orig[-curve.degree - 1]
    u0 = Fraction.from_float(t0)
    u1 = Fraction.from_float(t1)
    tol_f = Fraction(1, 10**12) * max(_ONE, dom_hi - dom_lo)
    if abs(u0 - dom_lo) <= tol_f and abs(u1 - dom_hi) <= tol_f:
        return curve
    if u0 < dom_lo:
        u0 = dom_lo
    if u1 > dom_hi:
        u1 = dom_hi
    if not (u1 > u0):
        raise ValueError("Trimmed BSplineCurve parameter range must be increasing.")
    p = curve.degree
    dim = curve.ambient_dimension
    hom: list[tuple[Fraction, ...]] = [
        tuple(
            _exact_scalar_fraction(pt[ax]) * _exact_scalar_fraction(w)
            for ax in range(dim)
        )
        + (_exact_scalar_fraction(w),)
        for pt, w in zip(curve.exact_control_points, curve.exact_weights, strict=True)
    ]
    knots = list(knots_orig)

    def insert_knot_once(u_ins: Fraction) -> None:
        nonlocal hom, knots
        n = len(hom)
        span = p
        for idx in range(p, n):
            if knots[idx] <= u_ins < knots[idx + 1]:
                span = idx
                break
        else:
            span = n - 1
        new_hom: list[tuple[Fraction, ...]] = []
        for i in range(n + 1):
            if i <= span - p:
                new_hom.append(hom[i])
            elif i >= span + 1:
                new_hom.append(hom[i - 1])
            else:
                denom = knots[i + p] - knots[i]
                alpha = _ZERO if denom == _ZERO else (u_ins - knots[i]) / denom
                one_m = _ONE - alpha
                new_hom.append(
                    tuple(
                        alpha * hom[i][ax] + one_m * hom[i - 1][ax]
                        for ax in range(dim + 1)
                    )
                )
        knots = knots[: span + 1] + [u_ins] + knots[span + 1 :]
        hom = new_hom

    for target in (u0, u1):
        if target in (dom_lo, dom_hi):
            continue
        mult = sum(1 for k in knots if k == target)
        for _ in range(max(0, p - mult)):
            insert_knot_once(target)

    first_u0 = knots.index(u0) if u0 > dom_lo else 0
    first_u1 = knots.index(u1) if u1 < dom_hi else len(hom)
    ctrl_start = max(0, first_u0 - 1) if u0 > dom_lo else 0
    ctrl_end = first_u1 if u1 < dom_hi else len(hom)
    sub_hom = hom[ctrl_start:ctrl_end]
    interior = [k for k in knots if u0 < k < u1]
    sub_knots = tuple([u0] * (p + 1) + interior + [u1] * (p + 1))
    sub_pts = tuple(tuple(row[ax] / row[-1] for ax in range(dim)) for row in sub_hom)
    sub_wts = tuple(row[-1] for row in sub_hom)
    return BSplineCurve(
        np.asarray([[float(c) for c in pt] for pt in sub_pts], dtype=np.float64),
        np.asarray([float(w) for w in sub_wts], dtype=np.float64),
        np.asarray([float(k) for k in sub_knots], dtype=np.float64),
        p,
        exact_control_points=sub_pts,
        exact_weights=sub_wts,
        exact_knots=sub_knots,
    )


def _is_untrimmed_rectangular_face(
    sheet: BRepModel, face_idx: int, expected_box: np.ndarray, /
) -> bool:
    """Verify face has a single outer loop matching the exact rectangular parameter box (no holes)."""
    loops = sheet.geometry.face_loops[face_idx]
    if len(loops) != 1 or not loops[0]:
        return False
    u0, v0 = float(expected_box[0, 0]), float(expected_box[0, 1])
    u1, v1 = float(expected_box[1, 0]), float(expected_box[1, 1])
    du, dv = u1 - u0, v1 - v0
    if du <= 0.0 or dv <= 0.0:
        return False
    tol_u = 1.0e-7 * max(1.0, du)
    tol_v = 1.0e-7 * max(1.0, dv)
    ranges = np.asarray(sheet.geometry.edge_ranges, dtype=np.float64)
    sampled_ring: list[np.ndarray] = []
    for ce in loops[0]:
        e_idx = sheet.geometry.coedge_edges[ce]
        sense = sheet.geometry.coedge_senses[ce]
        pcurve = sheet.geometry.pcurves[ce]
        t_lo, t_hi = float(ranges[e_idx, 0]), float(ranges[e_idx, 1])
        ts = (
            np.linspace(t_lo, t_hi, 5, dtype=np.float64)
            if sense == 1
            else np.linspace(t_hi, t_lo, 5, dtype=np.float64)
        )
        pts = np.asarray(
            pcurve.evaluate(jnp.asarray(ts, dtype=jnp.float64)), dtype=np.float64
        )
        on_u0 = bool(np.all(np.abs(pts[:, 0] - u0) <= tol_u))
        on_u1 = bool(np.all(np.abs(pts[:, 0] - u1) <= tol_u))
        on_v0 = bool(np.all(np.abs(pts[:, 1] - v0) <= tol_v))
        on_v1 = bool(np.all(np.abs(pts[:, 1] - v1) <= tol_v))
        if not (on_u0 or on_u1 or on_v0 or on_v1):
            return False
        if bool(
            np.any(pts[:, 0] < u0 - tol_u)
            or np.any(pts[:, 0] > u1 + tol_u)
            or np.any(pts[:, 1] < v0 - tol_v)
            or np.any(pts[:, 1] > v1 + tol_v)
        ):
            return False
        sampled_ring.extend(pts[:-1])
    if len(sampled_ring) < 3:
        return False
    poly = np.asarray(sampled_ring, dtype=np.float64)
    area = 0.5 * abs(
        float(
            np.sum(
                poly[:, 0] * np.roll(poly[:, 1], -1)
                - np.roll(poly[:, 0], -1) * poly[:, 1]
            )
        )
    )
    box_area = du * dv
    return abs(area - box_area) <= 1.0e-5 * max(1.0, box_area)


def _planar_sheet_to_profile(
    sheet: BRepModel, face_index: int, /
) -> tuple[PlanarProfile, np.ndarray] | None:
    """Reconstruct an exact PlanarProfile and oriented unit normal from a PlanePatch face."""
    patch = sheet.patches[face_index]
    if not isinstance(patch, PlanePatch):
        return None
    geometry = sheet.geometry
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[face_index])
    origin = np.asarray(patch.origin, dtype=np.float64)
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    normal_raw = np.cross(e1, e2)
    n_len = float(binary64_norm(normal_raw))
    if not n_len > 0.0:
        return None
    unit_normal = (orient / n_len) * normal_raw

    # Build orthonormal ProfilePlane aligned with patch axes.
    e1_len = float(binary64_norm(e1))
    x_axis = e1 / e1_len
    y_axis = np.cross(normal_raw / n_len, x_axis)
    # Linear map from patch (u, v) to orthonormal (x, y).
    e2_x = float(np.dot(e2, x_axis))
    e2_y = float(np.dot(e2, y_axis))
    is_identity_chart = (
        abs(e1_len - 1.0) <= 1.0e-14
        and abs(e2_x) <= 1.0e-14
        and abs(e2_y - 1.0) <= 1.0e-14
    )

    def map_uv(pt2: np.ndarray) -> tuple[float, float]:
        if is_identity_chart:
            return float(pt2[0]), float(pt2[1])
        return float(e1_len * pt2[0] + e2_x * pt2[1]), float(e2_y * pt2[1])

    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    loops_out: list[ProfileLoop] = []
    for loop in geometry.face_loops[face_index]:
        verts: list[tuple[float, float]] = []
        segs: list[ProfileSegment] = []
        for ce in loop:
            edge = geometry.coedge_edges[ce]
            sense = geometry.coedge_senses[ce]
            pcurve = geometry.pcurves[ce]
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            t_start = t0 if sense == 1 else t1
            pt_start = np.asarray(
                pcurve.evaluate(jnp.asarray(t_start, dtype=jnp.float64)),
                dtype=np.float64,
            )
            verts.append(map_uv(pt_start))
            if isinstance(pcurve, (LineCurve, ExactLineCurve)):
                segs.append(ProfileLine())
            elif isinstance(pcurve, (CircleCurve, EllipseCurve)) and is_identity_chart:
                if sense == 1:
                    segs.append(ProfileCurveUse(pcurve, t0, t1))
                else:
                    if isinstance(pcurve, CircleCurve):
                        mirrored = CircleCurve(
                            pcurve.center,
                            pcurve.first_axis,
                            -pcurve.second_axis,
                            pcurve.radius,
                        )
                    else:
                        mirrored = EllipseCurve(
                            pcurve.center,
                            pcurve.first_axis,
                            -pcurve.second_axis,
                            pcurve.first_radius,
                            pcurve.second_radius,
                        )
                    segs.append(ProfileCurveUse(mirrored, -t1, -t0))
            elif isinstance(pcurve, BSplineCurve) and is_identity_chart:
                trimmed = _trim_bspline_curve_1d(pcurve, t0, t1)
                if sense == 1:
                    segs.append(trimmed)
                else:
                    ctrl = np.asarray(trimmed.control_points, dtype=np.float64)[::-1]
                    wts = np.asarray(trimmed.weights, dtype=np.float64)[::-1]
                    ks = np.asarray(trimmed.knots, dtype=np.float64)
                    ks_rev = ks[0] + ks[-1] - ks[::-1]
                    e_pts = tuple(reversed(trimmed.exact_control_points))
                    e_wts = tuple(reversed(trimmed.exact_weights))
                    ek = tuple(_exact_scalar_fraction(k) for k in trimmed.exact_knots)
                    ek_rev = tuple(ek[0] + ek[-1] - k for k in reversed(ek))
                    segs.append(
                        BSplineCurve(
                            ctrl,
                            wts,
                            ks_rev,
                            trimmed.degree,
                            exact_control_points=e_pts,
                            exact_weights=e_wts,
                            exact_knots=ek_rev,
                        )
                    )
            else:
                return None
        loops_out.append(ProfileLoop(tuple(verts), tuple(segs)))

    if not loops_out:
        return None
    plane = ProfilePlane(
        (float(origin[0]), float(origin[1]), float(origin[2])),
        (float(x_axis[0]), float(x_axis[1]), float(x_axis[2])),
        (float(y_axis[0]), float(y_axis[1]), float(y_axis[2])),
    )
    profile = PlanarProfile(plane, loops_out[0], holes=tuple(loops_out[1:]))
    return profile, unit_normal


def _thicken_planar_sheet(
    sheet: BRepModel,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    extracted = _planar_sheet_to_profile(sheet, 0)
    if extracted is None:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Planar sheet loop uses an unsupported non-orthonormal curved p-curve.",
        )
    profile, unit_normal = extracted
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    shifted_origin = (
        np.asarray(profile.plane.origin, dtype=np.float64) + d_lo * unit_normal
    )
    shifted_plane = ProfilePlane(
        (float(shifted_origin[0]), float(shifted_origin[1]), float(shifted_origin[2])),
        profile.plane.x_axis,
        profile.plane.y_axis,
    )
    shifted_profile = PlanarProfile(
        shifted_plane,
        profile.outer,
        holes=profile.holes,
        endpoint_gap_bounds=profile.endpoint_gap_bounds,
    )
    extrude_vec = (d_hi - d_lo) * unit_normal
    solid = brep_extrusion(
        shifted_profile,
        extrude_vec,
        coordinate_contract=sheet.coordinate_contract,
        tessellation=tessellation,
        source_id=source_id,
    )
    # In brep_extrusion, cap faces are parallel to unit_normal (base + top); side walls are created.
    cap_faces: list[int] = []
    wall_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, PlanePatch):
            n_f = np.cross(
                np.asarray(p_f.first_axis, dtype=np.float64),
                np.asarray(p_f.second_axis, dtype=np.float64),
            )
            nl = float(binary64_norm(n_f))
            if (
                nl > 0.0
                and float(binary64_norm(np.cross(n_f / nl, unit_normal))) <= 1.0e-9
            ):
                cap_faces.append(f_idx)
                continue
        wall_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: cap_faces if cap_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(wall_faces) if cap_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact planar extrusion thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_cylinder_sheet(
    sheet: BRepModel,
    patch: CylinderPatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
    uv_override: tuple[float, float, float, float] | None = None,
    normal_sign_override: int | None = None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn or partial-arc cylindrical open sheet."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Cylindrical sheet thickening requires an untrimmed rectangular face without holes.",
        )
    if uv_override is not None:
        u0, u1, v0, v1 = uv_override
    else:
        u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
        u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_len = float(binary64_norm(axis))
    axis_unit = axis / axis_len
    frame_det = float(np.dot(np.cross(e1, e2), axis_unit))
    normal_sign = (
        normal_sign_override
        if normal_sign_override is not None
        else orient * (1 if frame_det >= 0.0 else -1)
    )

    radius = float(patch.radius)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_a = radius + normal_sign * d_lo
    r_b = radius + normal_sign * d_hi
    r_inner, r_outer = min(r_a, r_b), max(r_a, r_b)
    if r_inner <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            f"Cylindrical sheet thickening collapses inner radius (R={radius:g}, thickness={thickness:g}).",
        )

    origin = np.asarray(patch.origin, dtype=np.float64)
    base_pt = origin + v0 * axis
    height = (v1 - v0) * axis_len
    if height <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            "Cylindrical sheet has non-positive axial height.",
        )
    span_u = u1 - u0
    if abs(span_u - _TWO_PI) <= 1.0e-12:
        plane = _axial_plane(base_pt, axis_unit)
        prof = PlanarProfile(
            plane,
            ProfileLoop.polygon(
                np.asarray(
                    (
                        (r_inner, 0.0),
                        (r_outer, 0.0),
                        (r_outer, height),
                        (r_inner, height),
                    ),
                    dtype=np.float64,
                )
            ),
        )
        solid = brep_revolution(
            prof,
            (0.0, 0.0),
            (0.0, 1.0),
            coordinate_contract=sheet.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )
    else:
        if not (0.0 < span_u < _TWO_PI):
            return _thicken_refusal(
                sheet,
                thickness,
                direction,
                "unresolved",
                f"Cylindrical sheet angular span ({span_u:g}) must lie in (0, 2pi].",
            )
        e1_unit = e1 / float(binary64_norm(e1))
        e2_unit = e2 / float(binary64_norm(e2))

        def trig_exact(angle: float) -> tuple[float, float]:
            c_val, s_val = cos(angle), sin(angle)
            if abs(c_val) <= 1.0e-15:
                c_val = 0.0
            elif abs(abs(c_val) - 1.0) <= 1.0e-15:
                c_val = 1.0 if c_val > 0.0 else -1.0
            if abs(s_val) <= 1.0e-15:
                s_val = 0.0
            elif abs(abs(s_val) - 1.0) <= 1.0e-15:
                s_val = 1.0 if s_val > 0.0 else -1.0
            return c_val, s_val

        c0, s0 = trig_exact(u0)
        c1, s1 = trig_exact(u1)
        p_in0 = (r_inner * c0, r_inner * s0)
        p_out0 = (r_outer * c0, r_outer * s0)
        p_out1 = (r_outer * c1, r_outer * s1)
        p_in1 = (r_inner * c1, r_inner * s1)
        cardinal = (
            (c0 in (-1.0, 0.0, 1.0))
            and (c1 in (-1.0, 0.0, 1.0))
            and (s0 in (-1.0, 0.0, 1.0))
            and (s1 in (-1.0, 0.0, 1.0))
        )
        if cardinal:
            loop = ProfileLoop(
                (p_in0, p_out0, p_out1, p_in1),
                (
                    ProfileLine(),
                    ProfileArc((0.0, 0.0), counterclockwise=True),
                    ProfileLine(),
                    ProfileArc((0.0, 0.0), counterclockwise=False),
                ),
            )
            gap_arg = None
        else:
            outer_circle = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), r_outer)
            inner_circle_cw = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, -1.0), r_inner)
            loop = ProfileLoop(
                (p_in0, p_out0, p_out1, p_in1),
                (
                    ProfileLine(),
                    ProfileCurveUse(outer_circle, u0, u1),
                    ProfileLine(),
                    ProfileCurveUse(inner_circle_cw, -u1, -u0),
                ),
            )
            gap_rows = (
                (0.0, 0.0),
                endpoint_gap_bounds(
                    outer_circle, (u0, u1), np.asarray((p_out0, p_out1), dtype=np.float64)
                ),
                (0.0, 0.0),
                endpoint_gap_bounds(
                    inner_circle_cw,
                    (-u1, -u0),
                    np.asarray((p_in1, p_in0), dtype=np.float64),
                ),
            )
            gap_arg = (
                (gap_rows,) if any(a > 0.0 or b > 0.0 for a, b in gap_rows) else None
            )

        plane_normal = np.cross(e1_unit, e2_unit)
        prof_plane = ProfilePlane(
            (float(base_pt[0]), float(base_pt[1]), float(base_pt[2])),
            (float(e1_unit[0]), float(e1_unit[1]), float(e1_unit[2])),
            (float(e2_unit[0]), float(e2_unit[1]), float(e2_unit[2])),
        )
        prof = PlanarProfile(prof_plane, loop, endpoint_gap_bounds=gap_arg)
        extrude_vec = height * axis_unit
        if float(np.dot(extrude_vec, plane_normal)) == 0.0:
            return _thicken_refusal(
                sheet,
                thickness,
                direction,
                "unresolved",
                "Cylindrical sheet axis is degenerate with its radial plane.",
            )
        solid = brep_extrusion(
            prof,
            extrude_vec,
            coordinate_contract=sheet.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )

    cyl_faces: list[int] = []
    rim_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, CylinderPatch):
            cyl_faces.append(f_idx)
        elif isinstance(p_f, RevolutionSurface):
            wit = _quadric_witness_for_face(solid, f_idx)
            if wit is not None and wit.family == "cylinder":
                cyl_faces.append(f_idx)
            else:
                rim_faces.append(f_idx)
        else:
            rim_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: cyl_faces if cyl_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(rim_faces) if cyl_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact cylindrical sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_cone_sheet(
    sheet: BRepModel,
    patch: ConePatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn conical open sheet via exact meridian revolution."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Conical sheet thickening requires an untrimmed rectangular face without holes.",
        )
    u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
    u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    if abs((u1 - u0) - _TWO_PI) > 1.0e-12:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Partial-arc conical sheet thickening is not supported without a full-turn chart.",
        )
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_len = float(binary64_norm(axis))
    axis_unit = axis / axis_len
    normal_sign = orient * (
        1 if float(np.dot(np.cross(e1, e2), axis_unit)) >= 0.0 else -1
    )

    alpha = float(patch.semi_angle)
    r_ref = float(patch.reference_radius)
    r0 = r_ref + v0 * tan(alpha)
    r1 = r_ref + v1 * tan(alpha)
    z0 = v0 * axis_len
    z1 = v1 * axis_len
    nr, nz = normal_sign * cos(alpha), -normal_sign * sin(alpha)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    p_a0 = (r0 + d_lo * nr, z0 + d_lo * nz)
    p_a1 = (r1 + d_lo * nr, z1 + d_lo * nz)
    p_b1 = (r1 + d_hi * nr, z1 + d_hi * nz)
    p_b0 = (r0 + d_hi * nr, z0 + d_hi * nz)
    if min(p_a0[0], p_a1[0], p_b0[0], p_b1[0]) <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            "Conical sheet thickening collapses radius across the symmetry axis.",
        )
    quad = (p_a0, p_b0, p_b1, p_a1)
    area2 = sum(
        quad[i][0] * quad[(i + 1) % 4][1] - quad[(i + 1) % 4][0] * quad[i][1]
        for i in range(4)
    )
    if area2 < 0.0:
        quad = (p_a0, p_a1, p_b1, p_b0)
    plane = _axial_plane(np.asarray(patch.origin, dtype=np.float64), axis_unit)
    prof = PlanarProfile(plane, ProfileLoop.polygon(np.asarray(quad, dtype=np.float64)))
    solid = brep_revolution(
        prof,
        (0.0, 0.0),
        (0.0, 1.0),
        coordinate_contract=sheet.coordinate_contract,
        tessellation=tessellation,
        source_id=source_id,
    )
    cone_faces: list[int] = []
    rim_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, ConePatch):
            cone_faces.append(f_idx)
        elif isinstance(p_f, RevolutionSurface):
            wit = _quadric_witness_for_face(solid, f_idx)
            if wit is not None and wit.family == "cone":
                cone_faces.append(f_idx)
            else:
                rim_faces.append(f_idx)
        else:
            rim_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: cone_faces if cone_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(rim_faces) if cone_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact conical sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_sphere_sheet(
    sheet: BRepModel,
    patch: SpherePatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn spherical zone or complete spherical sheet."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Spherical sheet thickening requires an untrimmed rectangular face without holes.",
        )
    u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
    u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_unit = axis / float(binary64_norm(axis))
    normal_sign = orient * (
        1 if float(np.dot(np.cross(e1, e2), axis_unit)) >= 0.0 else -1
    )
    radius = float(patch.radius)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_a, r_b = radius + normal_sign * d_lo, radius + normal_sign * d_hi
    r_inner, r_outer = min(r_a, r_b), max(r_a, r_b)
    if r_inner <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            f"Spherical sheet thickening collapses inner radius (R={radius:g}, thickness={thickness:g}).",
        )
    if abs((u1 - u0) - _TWO_PI) > 1.0e-12:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Partial-longitude spherical sheet thickening requires a full-turn longitude chart.",
        )
    center = np.asarray(patch.center, dtype=np.float64)
    if abs(v0 + 0.5 * pi) <= 1.0e-12 and abs(v1 - 0.5 * pi) <= 1.0e-12:
        outer_s = brep_sphere(
            r_outer,
            center=center,
            axis=axis_unit,
            coordinate_contract=sheet.coordinate_contract,
            source_id=f"{source_id}-outer",
        )
        inner_s = brep_sphere(
            r_inner,
            center=center,
            axis=axis_unit,
            coordinate_contract=sheet.coordinate_contract,
            source_id=f"{source_id}-inner",
        )
        solid = _merge_two_shell_solid(
            outer_s, inner_s, source_id=source_id, tessellation=tessellation
        )
    else:
        p_in0 = (r_inner * cos(v0), r_inner * sin(v0))
        p_out0 = (r_outer * cos(v0), r_outer * sin(v0))
        p_out1 = (r_outer * cos(v1), r_outer * sin(v1))
        p_in1 = (r_inner * cos(v1), r_inner * sin(v1))
        outer_c = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), r_outer)
        inner_c = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, -1.0), r_inner)
        loop = ProfileLoop(
            (p_in0, p_out0, p_out1, p_in1),
            (
                ProfileLine(),
                ProfileCurveUse(outer_c, v0, v1),
                ProfileLine(),
                ProfileCurveUse(inner_c, -v1, -v0),
            ),
        )
        gap_rows = (
            (0.0, 0.0),
            endpoint_gap_bounds(
                outer_c, (v0, v1), np.asarray((p_out0, p_out1), dtype=np.float64)
            ),
            (0.0, 0.0),
            endpoint_gap_bounds(
                inner_c, (-v1, -v0), np.asarray((p_in1, p_in0), dtype=np.float64)
            ),
        )
        has_gap = any(a > 0.0 or b > 0.0 for a, b in gap_rows)
        plane = _axial_plane(center, axis_unit)
        prof = PlanarProfile(
            plane, loop, endpoint_gap_bounds=(gap_rows,) if has_gap else None
        )
        solid = brep_revolution(
            prof,
            (0.0, 0.0),
            (0.0, 1.0),
            coordinate_contract=sheet.coordinate_contract,
            tessellation=tessellation,
            source_id=source_id,
        )
    sph_faces: list[int] = []
    rim_faces: list[int] = []
    for f_idx, p_f in enumerate(solid.patches):
        if isinstance(p_f, SpherePatch):
            sph_faces.append(f_idx)
        elif isinstance(p_f, RevolutionSurface):
            wit = _quadric_witness_for_face(solid, f_idx)
            if wit is not None and wit.family == "sphere":
                sph_faces.append(f_idx)
            else:
                rim_faces.append(f_idx)
        else:
            rim_faces.append(f_idx)
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: sph_faces if sph_faces else list(range(len(solid.patches)))},
        include_solid_pair=False,
        created_target_faces=frozenset(rim_faces) if sph_faces else frozenset(),
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact spherical sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


def _thicken_torus_sheet(
    sheet: BRepModel,
    patch: TorusPatch,
    thickness: float,
    direction: ShellDirection,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken an untrimmed full-turn toroidal sheet."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    if not _is_untrimmed_rectangular_face(sheet, 0, bounds):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Toroidal sheet thickening requires an untrimmed rectangular face without holes.",
        )
    u0, v0 = float(bounds[0, 0]), float(bounds[0, 1])
    u1, v1 = float(bounds[1, 0]), float(bounds[1, 1])
    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    axis = np.asarray(patch.axis, dtype=np.float64)
    axis_unit = axis / float(binary64_norm(axis))
    normal_sign = orient * (
        1 if float(np.dot(np.cross(e1, e2), axis_unit)) >= 0.0 else -1
    )
    major = float(patch.major_radius)
    minor = float(patch.minor_radius)
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    r_a, r_b = minor + normal_sign * d_lo, minor + normal_sign * d_hi
    r_inner, r_outer = min(r_a, r_b), max(r_a, r_b)
    if r_inner <= 0.0 or r_outer >= major:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unresolved",
            f"Toroidal sheet thickening violates 0 < r < R (r_in={r_inner:g}, r_out={r_outer:g}, R={major:g}).",
        )
    if abs((u1 - u0) - _TWO_PI) > 1.0e-12 or abs((v1 - v0) - _TWO_PI) > 1.0e-12:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Partial toroidal sheet thickening requires a full-turn torus chart.",
        )
    center = np.asarray(patch.center, dtype=np.float64)
    outer_t = brep_torus(
        major,
        r_outer,
        center=center,
        axis=axis_unit,
        coordinate_contract=sheet.coordinate_contract,
        source_id=f"{source_id}-outer",
    )
    inner_t = brep_torus(
        major,
        r_inner,
        center=center,
        axis=axis_unit,
        coordinate_contract=sheet.coordinate_contract,
        source_id=f"{source_id}-inner",
    )
    solid = _merge_two_shell_solid(
        outer_t, inner_t, source_id=source_id, tessellation=tessellation
    )
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: [0, 1]},
        include_solid_pair=False,
    )
    return BRepThickenResult(
        status="certified",
        reason="certified exact toroidal sheet thickening",
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=None,
        association_graph=graph,
    )


# ---------------------------------------------------------------------------
# Interval arithmetic & certified BSplineSurfacePatch offset thickening


def _iv_add(a: _IntervalScalar, b: _IntervalScalar, /) -> _IntervalScalar:
    return float(np.nextafter(a[0] + b[0], -np.inf)), float(
        np.nextafter(a[1] + b[1], np.inf)
    )


def _iv_sub(a: _IntervalScalar, b: _IntervalScalar, /) -> _IntervalScalar:
    return float(np.nextafter(a[0] - b[1], -np.inf)), float(
        np.nextafter(a[1] - b[0], np.inf)
    )


def _iv_mul(a: _IntervalScalar, b: _IntervalScalar, /) -> _IntervalScalar:
    prods = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return float(np.nextafter(min(prods), -np.inf)), float(
        np.nextafter(max(prods), np.inf)
    )


def _iv_div_pos(num: _IntervalScalar, den: _IntervalScalar, /) -> _IntervalScalar:
    inv = (
        float(np.nextafter(1.0 / den[1], -np.inf)),
        float(np.nextafter(1.0 / den[0], np.inf)),
    )
    return _iv_mul(num, inv)


def _iv_sqrt_nonneg(a: _IntervalScalar, /) -> _IntervalScalar:
    lo = 0.0 if a[0] <= 0.0 else float(np.nextafter(sqrt(a[0]), -np.inf))
    hi = 0.0 if a[1] <= 0.0 else float(np.nextafter(sqrt(a[1]), np.inf))
    return max(0.0, lo), hi


def _iv_vec3_const(vec: np.ndarray, /) -> _IntervalVec3:
    arr = np.asarray(vec, dtype=np.float64)
    return arr.copy(), arr.copy()


def _iv_vec3_from_fractions(
    bounds: tuple[tuple[Fraction, Fraction], ...], /
) -> _IntervalVec3:
    lo = np.asarray(tuple(fraction_down(b[0]) for b in bounds), dtype=np.float64)
    hi = np.asarray(tuple(fraction_up(b[1]) for b in bounds), dtype=np.float64)
    return lo, hi


def _iv_vec3_add(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    return (
        np.nextafter(a[0] + b[0], -np.inf),
        np.nextafter(a[1] + b[1], np.inf),
    )


def _iv_vec3_sub(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    return (
        np.nextafter(a[0] - b[1], -np.inf),
        np.nextafter(a[1] - b[0], np.inf),
    )


def _iv_vec3_scale(scalar: _IntervalScalar, vec: _IntervalVec3, /) -> _IntervalVec3:
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for ax in range(3):
        c_lo, c_hi = _iv_mul(scalar, (float(vec[0][ax]), float(vec[1][ax])))
        lo[ax], hi[ax] = c_lo, c_hi
    return lo, hi


def _iv_vec3_dot(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalScalar:
    acc = (0.0, 0.0)
    for ax in range(3):
        acc = _iv_add(
            acc,
            _iv_mul(
                (float(a[0][ax]), float(a[1][ax])),
                (float(b[0][ax]), float(b[1][ax])),
            ),
        )
    return acc


def _iv_vec3_cross(a: _IntervalVec3, b: _IntervalVec3, /) -> _IntervalVec3:
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for ax, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
        p1 = _iv_mul((float(a[0][i]), float(a[1][i])), (float(b[0][j]), float(b[1][j])))
        p2 = _iv_mul((float(a[0][j]), float(a[1][j])), (float(b[0][i]), float(b[1][i])))
        lo[ax], hi[ax] = _iv_sub(p1, p2)
    return lo, hi


def _iv_vec3_norm_sq(a: _IntervalVec3, /) -> _IntervalScalar:
    acc = (0.0, 0.0)
    for ax in range(3):
        c0, c1 = float(a[0][ax]), float(a[1][ax])
        if c0 <= 0.0 <= c1:
            sq_lo = 0.0
            sq_hi = max(c0 * c0, c1 * c1)
        else:
            sq_lo = min(c0 * c0, c1 * c1)
            sq_hi = max(c0 * c0, c1 * c1)
        acc = _iv_add(
            acc,
            (
                max(0.0, float(np.nextafter(sq_lo, -np.inf))),
                float(np.nextafter(sq_hi, np.inf)),
            ),
        )
    return max(0.0, acc[0]), acc[1]


def _iv_vec3_norm_upper(a: _IntervalVec3, /) -> float:
    return _iv_sqrt_nonneg(_iv_vec3_norm_sq(a))[1]


@dataclass(frozen=True, slots=True)
class _SurfaceJetEnclosure:
    su: _IntervalVec3
    sv: _IntervalVec3
    normal: _IntervalVec3
    nu: _IntervalVec3
    nv: _IntervalVec3
    j_lower: float
    kappa_max_upper: float


def _enclose_surface_jet(
    du: _IntervalVec3,
    dv: _IntervalVec3,
    duu: _IntervalVec3,
    duv: _IntervalVec3,
    dvv: _IntervalVec3,
    orient: int,
    /,
) -> _SurfaceJetEnclosure | None:
    """Enclose unit normal, normal derivatives, Jacobian lower bound, and kappa_max upper bound."""
    j_vec = _iv_vec3_cross(du, dv)
    j2 = _iv_vec3_norm_sq(j_vec)
    if not (j2[0] > 0.0 and isfinite(j2[1])):
        return None
    j_norm = _iv_sqrt_nonneg(j2)
    if not (j_norm[0] > 0.0):
        return None
    inv_j = _iv_div_pos((1.0, 1.0), j_norm)
    sign_iv = (float(orient), float(orient))
    n_raw = _iv_vec3_scale(inv_j, j_vec)
    n_unit = _iv_vec3_scale(sign_iv, n_raw)

    # Normal derivatives via Weingarten: J_u = S_uu x S_v + S_u x S_uv, n_u = s * (J_u - (J_u . n_raw) * n_raw) / J.
    ju = _iv_vec3_add(_iv_vec3_cross(duu, dv), _iv_vec3_cross(du, duv))
    jv = _iv_vec3_add(_iv_vec3_cross(duv, dv), _iv_vec3_cross(du, dvv))
    ju_proj = _iv_vec3_sub(ju, _iv_vec3_scale(_iv_vec3_dot(ju, n_raw), n_raw))
    jv_proj = _iv_vec3_sub(jv, _iv_vec3_scale(_iv_vec3_dot(jv, n_raw), n_raw))
    nu = _iv_vec3_scale(_iv_mul(sign_iv, inv_j), ju_proj)
    nv = _iv_vec3_scale(_iv_mul(sign_iv, inv_j), jv_proj)

    # First & second fundamental forms for exact principal curvature upper bound.
    e_ff = _iv_vec3_dot(du, du)
    f_ff = _iv_vec3_dot(du, dv)
    g_ff = _iv_vec3_dot(dv, dv)
    l_ff = _iv_vec3_dot(duu, n_unit)
    m_ff = _iv_vec3_dot(duv, n_unit)
    n_ff = _iv_vec3_dot(dvv, n_unit)
    num_h = _iv_add(
        _iv_sub(_iv_mul(e_ff, n_ff), _iv_mul((2.0, 2.0), _iv_mul(f_ff, m_ff))),
        _iv_mul(g_ff, l_ff),
    )
    h_mean = _iv_div_pos(num_h, _iv_mul((2.0, 2.0), j2))
    k_gauss = _iv_div_pos(_iv_sub(_iv_mul(l_ff, n_ff), _iv_mul(m_ff, m_ff)), j2)
    h_abs_hi = max(abs(h_mean[0]), abs(h_mean[1]))
    h2 = _iv_mul(h_mean, h_mean)
    disc = _iv_sub(h2, k_gauss)
    kappa_max = float(
        np.nextafter(
            h_abs_hi + _iv_sqrt_nonneg((max(0.0, disc[0]), max(0.0, disc[1])))[1], np.inf
        )
    )
    return _SurfaceJetEnclosure(
        su=du,
        sv=dv,
        normal=n_unit,
        nu=nu,
        nv=nv,
        j_lower=j_norm[0],
        kappa_max_upper=kappa_max,
    )


def _certify_bspline_offset_regularity(
    patch: BSplineSurfacePatch,
    orient: int,
    max_abs_offset: float,
    /,
    *,
    max_depth: int = 7,
    max_tiles: int = 1024,
) -> tuple[bool, float, float, str]:
    """Certify whole-domain regularity J > 0 and |d| * kappa_max < 1 via rational Bernstein Hessians."""
    spans = patch.prepare_spans()
    if not spans.spans:
        return False, 0.0, float("inf"), "B-spline surface has an empty parameter domain."
    min_j = float("inf")
    max_kappa = 0.0
    processed = 0
    for span in spans.spans:
        (raw_u0, raw_u1), (raw_v0, raw_v1) = span.parameter_bounds
        u0 = (
            raw_u0 if isinstance(raw_u0, Fraction) else Fraction.from_float(float(raw_u0))
        )
        u1 = (
            raw_u1 if isinstance(raw_u1, Fraction) else Fraction.from_float(float(raw_u1))
        )
        v0 = (
            raw_v0 if isinstance(raw_v0, Fraction) else Fraction.from_float(float(raw_v0))
        )
        v1 = (
            raw_v1 if isinstance(raw_v1, Fraction) else Fraction.from_float(float(raw_v1))
        )
        if u1 <= u0 or v1 <= v0:
            continue
        queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
            ((u0, v0, u1, v1, 0),)
        )
        while queue:
            if processed >= max_tiles:
                return (
                    False,
                    0.0,
                    float("inf"),
                    "Offset regularity proof exceeded adaptive tile budget.",
                )
            tu0, tv0, tu1, tv1, depth = queue.popleft()
            processed += 1
            h_enc = span.enclose_hessian(((tu0, tu1), (tv0, tv1)))
            if not h_enc.positive_denominator:
                return (
                    False,
                    0.0,
                    float("inf"),
                    "B-spline surface denominator is not strictly positive.",
                )
            jet = _enclose_surface_jet(
                _iv_vec3_from_fractions(h_enc.du_bounds),
                _iv_vec3_from_fractions(h_enc.dv_bounds),
                _iv_vec3_from_fractions(h_enc.duu_bounds),
                _iv_vec3_from_fractions(h_enc.duv_bounds),
                _iv_vec3_from_fractions(h_enc.dvv_bounds),
                orient,
            )
            if jet is not None and max_abs_offset * jet.kappa_max_upper < 1.0:
                min_j = min(min_j, jet.j_lower)
                max_kappa = max(max_kappa, jet.kappa_max_upper)
                continue
            # Check midpoint for concrete violation before splitting.
            um, vm = (tu0 + tu1) / 2, (tv0 + tv1) / 2
            mid_enc = span.enclose_hessian(((um, um), (vm, vm)))
            mid_jet = _enclose_surface_jet(
                _iv_vec3_from_fractions(mid_enc.du_bounds),
                _iv_vec3_from_fractions(mid_enc.dv_bounds),
                _iv_vec3_from_fractions(mid_enc.duu_bounds),
                _iv_vec3_from_fractions(mid_enc.duv_bounds),
                _iv_vec3_from_fractions(mid_enc.dvv_bounds),
                orient,
            )
            if mid_jet is None:
                return (
                    False,
                    0.0,
                    float("inf"),
                    f"Base surface degenerates near (u={float(um):.4f}, v={float(vm):.4f}).",
                )
            if max_abs_offset * mid_jet.kappa_max_upper >= 1.0:
                return (
                    False,
                    0.0,
                    mid_jet.kappa_max_upper,
                    f"Offset distance |d|={max_abs_offset:g} violates regularity bound "
                    f"|d|*kappa_max < 1 (kappa_max >= {mid_jet.kappa_max_upper:.4g} near "
                    f"u={float(um):.4f}, v={float(vm):.4f}).",
                )
            if depth >= max_depth:
                return (
                    False,
                    0.0,
                    float("inf"),
                    f"Could not certify |d|*kappa_max < 1 on tile [{float(tu0):.4f}, {float(tu1):.4f}] x [{float(tv0):.4f}, {float(tv1):.4f}].",
                )
            queue.append((tu0, tv0, um, vm, depth + 1))
            queue.append((um, tv0, tu1, vm, depth + 1))
            queue.append((tu0, vm, um, tv1, depth + 1))
            queue.append((um, vm, tu1, tv1, depth + 1))

    if not (isfinite(min_j) and min_j > 0.0 and max_abs_offset * max_kappa < 1.0):
        return False, 0.0, max_kappa, "Failed to certify positive offset regularity."
    offset_j_lower = min_j * (1.0 - max_abs_offset * max_kappa) ** 2
    return True, offset_j_lower, max_kappa, ""


def _bspline_basis_row(
    knots: np.ndarray, degree: int, n_ctrl: int, u: float
) -> np.ndarray:
    row = np.zeros((n_ctrl,), dtype=np.float64)
    if u >= float(knots[n_ctrl]):
        row[n_ctrl - 1] = 1.0
        return row
    if u <= float(knots[degree]):
        row[0] = 1.0
        return row
    span = int(np.searchsorted(knots, u, side="right")) - 1
    span = max(degree, min(span, n_ctrl - 1))
    basis = np.zeros((degree + 1,), dtype=np.float64)
    basis[0] = 1.0
    for p in range(1, degree + 1):
        nxt = np.zeros((degree + 1,), dtype=np.float64)
        for r in range(p):
            left = u - float(knots[span - p + 1 + r])
            right = float(knots[span + 1 + r]) - u
            denom = right + left
            if denom == 0.0:
                continue
            saved = basis[r] / denom
            nxt[r] += right * saved
            nxt[r + 1] += left * saved
        basis = nxt
    row[span - degree : span + 1] = basis
    return row


def _eval_base_grid_and_normals(
    patch: BSplineSurfacePatch, orient: int, u_vals: np.ndarray, v_vals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate surface points and oriented unit normals on a tensor-product grid in one batch."""
    (u0, v0), (u1, v1) = patch.parameter_domain
    eps_u = 1.0e-7 * (u1 - u0)
    eps_v = 1.0e-7 * (v1 - v0)
    uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
    u_plus = np.minimum(uu + eps_u, u1)
    u_minus = np.maximum(uu - eps_u, u0)
    v_plus = np.minimum(vv + eps_v, v1)
    v_minus = np.maximum(vv - eps_v, v0)
    du_step = (u_plus - u_minus)[..., None]
    dv_step = (v_plus - v_minus)[..., None]

    grid_0 = np.stack((uu, vv), axis=-1)
    grid_up = np.stack((u_plus, vv), axis=-1)
    grid_um = np.stack((u_minus, vv), axis=-1)
    grid_vp = np.stack((uu, v_plus), axis=-1)
    grid_vm = np.stack((uu, v_minus), axis=-1)
    stacked = jnp.asarray(
        np.stack((grid_0, grid_up, grid_um, grid_vp, grid_vm), axis=0),
        dtype=jnp.float64,
    )
    evaluated = np.asarray(patch.evaluate(stacked), dtype=np.float64)
    pts = evaluated[0]
    su = (evaluated[1] - evaluated[2]) / du_step
    sv = (evaluated[3] - evaluated[4]) / dv_step
    n_raw = float(orient) * np.cross(su, sv)
    n_norms = np.linalg.norm(n_raw, axis=-1, keepdims=True)
    return pts, n_raw / n_norms


def _fit_offset_bspline_surface(
    base: BSplineSurfacePatch,
    orient: int,
    distance: float,
    u_spans: int,
    v_spans: int,
    degree_u: int,
    degree_v: int,
    /,
) -> BSplineSurfacePatch:
    """Interpolate S(u, v) + distance * n(u, v) at Greville abscissae."""
    u_k_exact = base.exact_u_knots
    v_k_exact = base.exact_v_knots
    u0_f = u_k_exact[base.u_degree]
    u1_f = u_k_exact[len(base.exact_control_points)]
    v0_f = v_k_exact[base.v_degree]
    v1_f = v_k_exact[len(base.exact_control_points[0])]

    def make_knots(
        a: Fraction,
        b: Fraction,
        deg: int,
        n_sp: int,
        base_knots: tuple[Fraction, ...],
    ) -> tuple[tuple[Fraction, ...], np.ndarray]:
        base_by_float = {float(v): v for v in base_knots if a < v < b}
        interior_list: list[Fraction] = []
        for k in range(1, n_sp):
            cand = a + (b - a) * Fraction(k, n_sp)
            cand_f = float(cand)
            if cand_f in base_by_float:
                interior_list.append(base_by_float[cand_f])
            else:
                interior_list.append(Fraction.from_float(cand_f))
        exact_k = (a,) * (deg + 1) + tuple(interior_list) + (b,) * (deg + 1)
        return exact_k, np.asarray([float(v) for v in exact_k], dtype=np.float64)

    uk_ex, uk_num = make_knots(u0_f, u1_f, degree_u, u_spans, u_k_exact)
    vk_ex, vk_num = make_knots(v0_f, v1_f, degree_v, v_spans, v_k_exact)
    nu = len(uk_num) - degree_u - 1
    nv = len(vk_num) - degree_v - 1

    u_grev = np.asarray(
        [float(np.mean(uk_num[i + 1 : i + degree_u + 1])) for i in range(nu)],
        dtype=np.float64,
    )
    v_grev = np.asarray(
        [float(np.mean(vk_num[j + 1 : j + degree_v + 1])) for j in range(nv)],
        dtype=np.float64,
    )
    u_grev[0], u_grev[-1] = float(u0_f), float(u1_f)
    v_grev[0], v_grev[-1] = float(v0_f), float(v1_f)

    base_pts_ro, base_nrms_ro = _eval_base_grid_and_normals(base, orient, u_grev, v_grev)
    base_pts = np.array(base_pts_ro, dtype=np.float64, copy=True)
    base_nrms = np.array(base_nrms_ro, dtype=np.float64, copy=True)
    # On C1-periodic seams, one-sided forward/backward FD normals differ by O(eps);
    # average them into a symmetric central normal so the fitted offset stays exact-closed.
    seam_scale = max(
        1.0, float(np.linalg.norm(np.ptp(base_pts.reshape((-1, 3)), axis=0)))
    )
    u_seam_c1 = (
        float(np.max(np.linalg.norm(base_pts[0] - base_pts[-1], axis=-1)))
        <= 1.0e-12 * seam_scale
        and float(np.max(np.linalg.norm(base_nrms[0] - base_nrms[-1], axis=-1))) <= 1.0e-3
    )
    if u_seam_c1:
        n_avg_u = base_nrms[0] + base_nrms[-1]
        n_avg_u = n_avg_u / np.linalg.norm(n_avg_u, axis=-1, keepdims=True)
        base_nrms[0] = n_avg_u
        base_nrms[-1] = n_avg_u
        p_avg_u = 0.5 * (base_pts[0] + base_pts[-1])
        base_pts[0] = p_avg_u
        base_pts[-1] = p_avg_u
    v_seam_c1 = (
        float(np.max(np.linalg.norm(base_pts[:, 0] - base_pts[:, -1], axis=-1)))
        <= 1.0e-12 * seam_scale
        and float(np.max(np.linalg.norm(base_nrms[:, 0] - base_nrms[:, -1], axis=-1)))
        <= 1.0e-3
    )
    if v_seam_c1:
        n_avg_v = base_nrms[:, 0] + base_nrms[:, -1]
        n_avg_v = n_avg_v / np.linalg.norm(n_avg_v, axis=-1, keepdims=True)
        base_nrms[:, 0] = n_avg_v
        base_nrms[:, -1] = n_avg_v
        p_avg_v = 0.5 * (base_pts[:, 0] + base_pts[:, -1])
        base_pts[:, 0] = p_avg_v
        base_pts[:, -1] = p_avg_v

    samples = base_pts + distance * base_nrms

    mat_u = np.stack(
        [_bspline_basis_row(uk_num, degree_u, nu, u) for u in u_grev.tolist()], axis=0
    )
    mat_v = np.stack(
        [_bspline_basis_row(vk_num, degree_v, nv, v) for v in v_grev.tolist()], axis=0
    )
    # Separable solve: solve along u, then along v.
    temp = np.linalg.solve(mat_u, samples.reshape((nu, nv * 3))).reshape((nu, nv, 3))
    ctrl = np.empty((nu, nv, 3), dtype=np.float64)
    for i in range(nu):
        ctrl[i] = np.linalg.solve(mat_v, temp[i])
    if u_seam_c1:
        ctrl[-1] = ctrl[0]
    if v_seam_c1:
        ctrl[:, -1] = ctrl[:, 0]

    wts = np.ones((nu, nv), dtype=np.float64)
    return BSplineSurfacePatch(
        ctrl,
        wts,
        uk_num,
        vk_num,
        degree_u,
        degree_v,
        exact_u_knots=uk_ex,
        exact_v_knots=vk_ex,
    )


def _find_surface_span(
    spans: Sequence[RationalBSplineSurfaceSpan],
    u0: Fraction,
    u1: Fraction,
    v0: Fraction,
    v1: Fraction,
    /,
) -> RationalBSplineSurfaceSpan:
    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    for sp in spans:
        pb = sp.parameter_bounds
        if pb[0][0] <= um <= pb[0][1] and pb[1][0] <= vm <= pb[1][1]:
            return sp
    return spans[0]


def _eval_offset_mvt_tile(
    base_spans: Sequence[RationalBSplineSurfaceSpan],
    off_spans: Sequence[RationalBSplineSurfaceSpan],
    orient: int,
    d_iv: _IntervalScalar,
    u0: Fraction,
    v0: Fraction,
    u1: Fraction,
    v1: Fraction,
    /,
) -> tuple[float, float, float, float] | None:
    b_sp = _find_surface_span(base_spans, u0, u1, v0, v1)
    o_sp = _find_surface_span(off_spans, u0, u1, v0, v1)
    b_h = b_sp.enclose_hessian(((u0, u1), (v0, v1)))
    o_h = o_sp.enclose_hessian(((u0, u1), (v0, v1)))
    if not (b_h.positive_denominator and o_h.positive_denominator):
        return None
    b_jet = _enclose_surface_jet(
        _iv_vec3_from_fractions(b_h.du_bounds),
        _iv_vec3_from_fractions(b_h.dv_bounds),
        _iv_vec3_from_fractions(b_h.duu_bounds),
        _iv_vec3_from_fractions(b_h.duv_bounds),
        _iv_vec3_from_fractions(b_h.dvv_bounds),
        orient,
    )
    o_jet = _enclose_surface_jet(
        _iv_vec3_from_fractions(o_h.du_bounds),
        _iv_vec3_from_fractions(o_h.dv_bounds),
        _iv_vec3_from_fractions(o_h.duu_bounds),
        _iv_vec3_from_fractions(o_h.duv_bounds),
        _iv_vec3_from_fractions(o_h.dvv_bounds),
        orient,
    )
    if b_jet is None or o_jet is None:
        return None

    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
    b_mid = b_sp.enclose(((um, um), (vm, vm)))
    o_mid = o_sp.enclose(((um, um), (vm, vm)))
    b_mid_h = b_sp.enclose_hessian(((um, um), (vm, vm)))
    o_mid_h = o_sp.enclose_hessian(((um, um), (vm, vm)))
    bm_jet = _enclose_surface_jet(
        _iv_vec3_from_fractions(b_mid_h.du_bounds),
        _iv_vec3_from_fractions(b_mid_h.dv_bounds),
        _iv_vec3_from_fractions(b_mid_h.duu_bounds),
        _iv_vec3_from_fractions(b_mid_h.duv_bounds),
        _iv_vec3_from_fractions(b_mid_h.dvv_bounds),
        orient,
    )
    om_jet = _enclose_surface_jet(
        _iv_vec3_from_fractions(o_mid_h.du_bounds),
        _iv_vec3_from_fractions(o_mid_h.dv_bounds),
        _iv_vec3_from_fractions(o_mid_h.duu_bounds),
        _iv_vec3_from_fractions(o_mid_h.duv_bounds),
        _iv_vec3_from_fractions(o_mid_h.dvv_bounds),
        orient,
    )
    if bm_jet is None or om_jet is None:
        return None

    b_val_m = _iv_vec3_from_fractions(b_mid.value_bounds)
    o_val_m = _iv_vec3_from_fractions(o_mid.value_bounds)
    target_m = _iv_vec3_add(b_val_m, _iv_vec3_scale(d_iv, bm_jet.normal))
    pos_mid = _iv_vec3_norm_upper(_iv_vec3_sub(o_val_m, target_m))

    hu = fraction_up((u1 - u0) / 2)
    hv = fraction_up((v1 - v0) / 2)
    hu_sym = (-hu, hu)
    hv_sym = (-hv, hv)

    du_mid = _iv_vec3_sub(
        om_jet.su, _iv_vec3_add(bm_jet.su, _iv_vec3_scale(d_iv, bm_jet.nu))
    )
    dv_mid = _iv_vec3_sub(
        om_jet.sv, _iv_vec3_add(bm_jet.sv, _iv_vec3_scale(d_iv, bm_jet.nv))
    )
    duu_diff = _iv_vec3_sub(
        _iv_vec3_from_fractions(o_h.duu_bounds),
        _iv_vec3_from_fractions(b_h.duu_bounds),
    )
    duv_diff = _iv_vec3_sub(
        _iv_vec3_from_fractions(o_h.duv_bounds),
        _iv_vec3_from_fractions(b_h.duv_bounds),
    )
    dvv_diff = _iv_vec3_sub(
        _iv_vec3_from_fractions(o_h.dvv_bounds),
        _iv_vec3_from_fractions(b_h.dvv_bounds),
    )
    du_tight = _iv_vec3_sub(
        _iv_vec3_add(
            du_mid,
            _iv_vec3_add(
                _iv_vec3_scale(hu_sym, duu_diff), _iv_vec3_scale(hv_sym, duv_diff)
            ),
        ),
        _iv_vec3_scale(d_iv, _iv_vec3_sub(b_jet.nu, bm_jet.nu)),
    )
    dv_tight = _iv_vec3_sub(
        _iv_vec3_add(
            dv_mid,
            _iv_vec3_add(
                _iv_vec3_scale(hu_sym, duv_diff), _iv_vec3_scale(hv_sym, dvv_diff)
            ),
        ),
        _iv_vec3_scale(d_iv, _iv_vec3_sub(b_jet.nv, bm_jet.nv)),
    )
    du_upper = _iv_vec3_norm_upper(du_tight)
    dv_upper = _iv_vec3_norm_upper(dv_tight)
    pos_ub = _iv_add(
        _iv_add((pos_mid, pos_mid), _iv_mul((hu, hu), (du_upper, du_upper))),
        _iv_mul((hv, hv), (dv_upper, dv_upper)),
    )[1]
    n_mid = _iv_vec3_norm_upper(_iv_vec3_sub(om_jet.normal, bm_jet.normal))
    nu_upper = _iv_vec3_norm_upper(_iv_vec3_sub(o_jet.nu, b_jet.nu))
    nv_upper = _iv_vec3_norm_upper(_iv_vec3_sub(o_jet.nv, b_jet.nv))
    chord_ub = _iv_add(
        _iv_add((n_mid, n_mid), _iv_mul((hu, hu), (nu_upper, nu_upper))),
        _iv_mul((hv, hv), (nv_upper, nv_upper)),
    )[1]
    ang_ub = (
        pi
        if chord_ub >= 2.0
        else float(np.nextafter(2.0 * asin(min(1.0, 0.5 * chord_ub)), np.inf))
    )
    ang_mid = (
        pi
        if n_mid >= 2.0
        else float(np.nextafter(2.0 * asin(min(1.0, 0.5 * n_mid)), np.inf))
    )
    return pos_ub, ang_ub, pos_mid, ang_mid


def _certify_offset_approximation_bounds(
    base: BSplineSurfacePatch,
    offset: BSplineSurfacePatch,
    orient: int,
    distance: float,
    pos_tol: float,
    ang_tol: float,
    /,
    *,
    max_tiles: int = 1024,
) -> tuple[bool, float, float]:
    """Certify continuous whole-domain position and normal-angle bounds via MVT intervals."""
    base_spans = base.prepare_spans().spans
    off_spans = offset.prepare_spans().spans
    u_breaks = sorted(
        {
            k
            for k in (*base.exact_u_knots, *offset.exact_u_knots)
            if base.exact_u_knots[base.u_degree]
            <= k
            <= base.exact_u_knots[len(base.exact_control_points)]
        }
    )
    v_breaks = sorted(
        {
            k
            for k in (*base.exact_v_knots, *offset.exact_v_knots)
            if base.exact_v_knots[base.v_degree]
            <= k
            <= base.exact_v_knots[len(base.exact_control_points[0])]
        }
    )
    d_iv = (distance, distance)

    heap: list[
        tuple[float, int, Fraction, Fraction, Fraction, Fraction, float, float]
    ] = []
    counter = 0
    for i in range(len(u_breaks) - 1):
        for j in range(len(v_breaks) - 1):
            u0, u1 = u_breaks[i], u_breaks[i + 1]
            v0, v1 = v_breaks[j], v_breaks[j + 1]
            res = _eval_offset_mvt_tile(
                base_spans, off_spans, orient, d_iv, u0, v0, u1, v1
            )
            if res is None:
                return False, float("inf"), float("inf")
            pos_ub, ang_ub, _, _ = res
            score = max(pos_ub / pos_tol, ang_ub / ang_tol)
            heapq.heappush(heap, (-score, counter, u0, v0, u1, v1, pos_ub, ang_ub))
            counter += 1

    processed = len(heap)
    while heap:
        neg_score, _, u0, v0, u1, v1, pos_ub, ang_ub = heap[0]
        if -neg_score <= 1.0:
            return True, max(item[6] for item in heap), max(item[7] for item in heap)
        if processed >= max_tiles:
            return False, max(item[6] for item in heap), max(item[7] for item in heap)
        heapq.heappop(heap)
        um, vm = (u0 + u1) / 2, (v0 + v1) / 2
        for cu0, cv0, cu1, cv1 in (
            (u0, v0, um, vm),
            (um, v0, u1, vm),
            (u0, vm, um, v1),
            (um, vm, u1, v1),
        ):
            res = _eval_offset_mvt_tile(
                base_spans, off_spans, orient, d_iv, cu0, cv0, cu1, cv1
            )
            if res is None:
                return False, float("inf"), float("inf")
            c_pos, c_ang, c_pos_mid, c_ang_mid = res
            if c_pos_mid > pos_tol or c_ang_mid > ang_tol:
                return False, max(pos_ub, c_pos), max(ang_ub, c_ang)
            c_score = max(c_pos / pos_tol, c_ang / ang_tol)
            heapq.heappush(heap, (-c_score, counter, cu0, cv0, cu1, cv1, c_pos, c_ang))
            counter += 1
            processed += 1

    return False, float("inf"), float("inf")


# Exact 1D rational B-spline knot insertion & degree elevation for boundary unification.


def _insert_knot_1d(
    hom_pts: tuple[tuple[Fraction, ...], ...],
    knots: tuple[Fraction, ...],
    degree: int,
    t: Fraction,
    /,
) -> tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]:
    n = len(hom_pts)
    k = max(
        i
        for i in range(degree, n)
        if knots[i] <= t and (i + 1 >= len(knots) or t < knots[i + 1])
    )
    new_knots = knots[: k + 1] + (t,) + knots[k + 1 :]
    dim = len(hom_pts[0])
    new_pts: list[tuple[Fraction, ...]] = []
    for i in range(n + 1):
        if i <= k - degree:
            new_pts.append(hom_pts[i])
        elif i >= k + 1:
            new_pts.append(hom_pts[i - 1])
        else:
            denom = knots[i + degree] - knots[i]
            alpha = (t - knots[i]) / denom
            one_m = _ONE - alpha
            new_pts.append(
                tuple(
                    one_m * hom_pts[i - 1][d] + alpha * hom_pts[i][d] for d in range(dim)
                )
            )
    return tuple(new_pts), new_knots


def _elevate_bezier_1d(
    seg: tuple[tuple[Fraction, ...], ...], target_deg: int, /
) -> tuple[tuple[Fraction, ...], ...]:
    pts = list(seg)
    dim = len(pts[0])
    while len(pts) - 1 < target_deg:
        p = len(pts) - 1
        nxt: list[tuple[Fraction, ...]] = []
        for i in range(p + 2):
            row = [_ZERO] * dim
            if i <= p:
                w = Fraction(p + 1 - i, p + 1)
                for d in range(dim):
                    row[d] += w * pts[i][d]
            if i > 0:
                w = Fraction(i, p + 1)
                for d in range(dim):
                    row[d] += w * pts[i - 1][d]
            nxt.append(tuple(row))
        pts = nxt
    return tuple(pts)


def _unify_1d_curves(
    first_pts: tuple[tuple[Fraction, ...], ...],
    first_knots: tuple[Fraction, ...],
    first_deg: int,
    second_pts: tuple[tuple[Fraction, ...], ...],
    second_knots: tuple[Fraction, ...],
    second_deg: int,
    /,
) -> tuple[
    tuple[tuple[Fraction, ...], ...],
    tuple[tuple[Fraction, ...], ...],
    tuple[Fraction, ...],
    int,
]:
    """Elevate & refine two 1D homogeneous B-spline curves on [a, b] to shared knots and degree."""
    target_deg = max(first_deg, second_deg)

    def to_c0_elevated(
        pts: tuple[tuple[Fraction, ...], ...],
        knots: tuple[Fraction, ...],
        deg: int,
    ) -> tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]]:
        if deg == target_deg:
            return pts, knots
        # Insert every interior knot to multiplicity deg (Bezier decomposition), elevate each span!
        a, b = knots[deg], knots[len(pts)]
        interior = sorted({k for k in knots if a < k < b})
        cur_p, cur_k = pts, knots
        for k_val in interior:
            mult = sum(1 for kv in cur_k if kv == k_val)
            for _ in range(deg - mult):
                cur_p, cur_k = _insert_knot_1d(cur_p, cur_k, deg, k_val)
        n_spans = len(interior) + 1
        elev_pts: list[tuple[Fraction, ...]] = []
        for s in range(n_spans):
            seg = cur_p[s * deg : (s + 1) * deg + 1]
            e_seg = _elevate_bezier_1d(seg, target_deg)
            if s == 0:
                elev_pts.extend(e_seg)
            else:
                elev_pts.extend(e_seg[1:])
        new_k = [a] * (target_deg + 1)
        for k_val in interior:
            new_k.extend([k_val] * target_deg)
        new_k.extend([b] * (target_deg + 1))
        return tuple(elev_pts), tuple(new_k)

    p1, k1 = to_c0_elevated(first_pts, first_knots, first_deg)
    p2, k2 = to_c0_elevated(second_pts, second_knots, second_deg)

    # Merge knot multiplicities.
    all_vals = sorted(set(k1) | set(k2))
    a, b = all_vals[0], all_vals[-1]
    for kv in all_vals:
        if kv in (a, b):
            continue
        m1 = sum(1 for x in k1 if x == kv)
        m2 = sum(1 for x in k2 if x == kv)
        target_m = max(m1, m2)
        for _ in range(target_m - m1):
            p1, k1 = _insert_knot_1d(p1, k1, target_deg, kv)
        for _ in range(target_m - m2):
            p2, k2 = _insert_knot_1d(p2, k2, target_deg, kv)
    return p1, p2, k1, target_deg


def _exact_surface_boundary_hom(
    patch: BSplineSurfacePatch, axis: int, side: int, /
) -> tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...], int]:
    ep = patch.exact_control_points
    ew = patch.exact_weights

    def to_frac(val: ExactScalar) -> Fraction:
        return val if isinstance(val, Fraction) else Fraction.from_float(float(val))

    if axis == 0:
        idx = 0 if side == 0 else len(ep) - 1
        pts_h = tuple(
            (
                to_frac(ep[idx][j][0]) * to_frac(ew[idx][j]),
                to_frac(ep[idx][j][1]) * to_frac(ew[idx][j]),
                to_frac(ep[idx][j][2]) * to_frac(ew[idx][j]),
                to_frac(ew[idx][j]),
            )
            for j in range(len(ep[idx]))
        )
        return pts_h, patch.exact_v_knots, patch.v_degree
    idx = 0 if side == 0 else len(ep[0]) - 1
    pts_h = tuple(
        (
            to_frac(ep[i][idx][0]) * to_frac(ew[i][idx]),
            to_frac(ep[i][idx][1]) * to_frac(ew[i][idx]),
            to_frac(ep[i][idx][2]) * to_frac(ew[i][idx]),
            to_frac(ew[i][idx]),
        )
        for i in range(len(ep))
    )
    return pts_h, patch.exact_u_knots, patch.u_degree


def _bspline_curve_from_hom(
    hom_pts: tuple[tuple[Fraction, ...], ...],
    knots: tuple[Fraction, ...],
    degree: int,
    /,
) -> BSplineCurve:
    pts_e = tuple((h[0] / h[3], h[1] / h[3], h[2] / h[3]) for h in hom_pts)
    wts_e = tuple(h[3] for h in hom_pts)
    pts_n = np.asarray([[float(c) for c in pt] for pt in pts_e], dtype=np.float64)
    wts_n = np.asarray([float(w) for w in wts_e], dtype=np.float64)
    k_n = np.asarray([float(k) for k in knots], dtype=np.float64)
    # Match exact shadow if binary64 equals exact; otherwise let BSplineCurve derive exact from binary64.
    pts_s = tuple(
        (
            Fraction.from_float(float(pts_n[i, 0])),
            Fraction.from_float(float(pts_n[i, 1])),
            Fraction.from_float(float(pts_n[i, 2])),
        )
        for i in range(len(pts_e))
    )
    wts_s = tuple(Fraction.from_float(float(wts_n[i])) for i in range(len(wts_e)))
    if pts_s == pts_e and wts_s == wts_e:
        return BSplineCurve(
            pts_n,
            wts_n,
            k_n,
            degree,
            exact_control_points=pts_e,
            exact_weights=wts_e,
            exact_knots=knots,
        )
    return BSplineCurve(pts_n, wts_n, k_n, degree, exact_knots=knots)


def _ruled_wall_patch_from_hom(
    c0_h: tuple[tuple[Fraction, ...], ...],
    c1_h: tuple[tuple[Fraction, ...], ...],
    u_knots: tuple[Fraction, ...],
    u_deg: int,
    /,
) -> BSplineSurfacePatch:
    n = len(c0_h)
    pts_n = np.empty((n, 2, 3), dtype=np.float64)
    wts_n = np.empty((n, 2), dtype=np.float64)
    pts_e: list[
        tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]
    ] = []
    wts_e: list[tuple[Fraction, Fraction]] = []
    for i in range(n):
        p0 = (c0_h[i][0] / c0_h[i][3], c0_h[i][1] / c0_h[i][3], c0_h[i][2] / c0_h[i][3])
        p1 = (c1_h[i][0] / c1_h[i][3], c1_h[i][1] / c1_h[i][3], c1_h[i][2] / c1_h[i][3])
        w0, w1 = c0_h[i][3], c1_h[i][3]
        pts_e.append((p0, p1))
        wts_e.append((w0, w1))
        pts_n[i, 0] = [float(c) for c in p0]
        pts_n[i, 1] = [float(c) for c in p1]
        wts_n[i, 0] = float(w0)
        wts_n[i, 1] = float(w1)
    vk_e = (_ZERO, _ZERO, _ONE, _ONE)
    uk_n = np.asarray([float(k) for k in u_knots], dtype=np.float64)
    vk_n = np.asarray((0.0, 0.0, 1.0, 1.0), dtype=np.float64)
    exact_match = all(
        Fraction.from_float(float(pts_n[i, j, ax])) == pts_e[i][j][ax]
        and Fraction.from_float(float(wts_n[i, j])) == wts_e[i][j]
        for i in range(n)
        for j in range(2)
        for ax in range(3)
    )
    if exact_match:
        return BSplineSurfacePatch(
            pts_n,
            wts_n,
            uk_n,
            vk_n,
            u_deg,
            1,
            exact_control_points=tuple(pts_e),
            exact_weights=tuple(wts_e),
            exact_u_knots=u_knots,
            exact_v_knots=vk_e,
        )
    return BSplineSurfacePatch(
        pts_n, wts_n, uk_n, vk_n, u_deg, 1, exact_u_knots=u_knots, exact_v_knots=vk_e
    )


def _unify_bspline_surfaces_pair(
    surf_lo: BSplineSurfacePatch, surf_hi: BSplineSurfacePatch, /
) -> tuple[BSplineSurfacePatch, BSplineSurfacePatch]:
    """Refine two BSplineSurfacePatch objects on the same UV domain to shared knots & degrees."""
    if (
        surf_lo.u_degree == surf_hi.u_degree
        and surf_lo.v_degree == surf_hi.v_degree
        and surf_lo.exact_u_knots == surf_hi.exact_u_knots
        and surf_lo.exact_v_knots == surf_hi.exact_v_knots
    ):
        return surf_lo, surf_hi

    def to_hom_grid(s: BSplineSurfacePatch) -> list[list[tuple[Fraction, ...]]]:
        ep, ew = s.exact_control_points, s.exact_weights

        def to_frac(val: ExactScalar) -> Fraction:
            return val if isinstance(val, Fraction) else Fraction.from_float(float(val))

        out: list[list[tuple[Fraction, ...]]] = []
        for i in range(len(ep)):
            row: list[tuple[Fraction, ...]] = []
            for j in range(len(ep[0])):
                w = to_frac(ew[i][j])
                c0 = to_frac(ep[i][j][0]) * w
                c1 = to_frac(ep[i][j][1]) * w
                c2 = to_frac(ep[i][j][2]) * w
                row.append((c0, c1, c2, w))
            out.append(row)
        return out

    g_lo = to_hom_grid(surf_lo)
    g_hi = to_hom_grid(surf_hi)
    # Unify along u (each v-column).
    u_lo_cols: list[tuple[tuple[Fraction, ...], ...]] = []
    u_hi_cols: list[tuple[tuple[Fraction, ...], ...]] = []
    uk_shared = surf_lo.exact_u_knots
    udeg_shared = max(surf_lo.u_degree, surf_hi.u_degree)
    # Use dummy first column of hi to unify each column of lo, and vice versa.
    ref_hi_col = tuple(g_hi[i][0] for i in range(len(g_hi)))
    ref_lo_col = tuple(g_lo[i][0] for i in range(len(g_lo)))
    for j in range(len(g_lo[0])):
        col = tuple(g_lo[i][j] for i in range(len(g_lo)))
        c1, _, uk_shared, udeg_shared = _unify_1d_curves(
            col,
            surf_lo.exact_u_knots,
            surf_lo.u_degree,
            ref_hi_col,
            surf_hi.exact_u_knots,
            surf_hi.u_degree,
        )
        u_lo_cols.append(c1)
    for j in range(len(g_hi[0])):
        col = tuple(g_hi[i][j] for i in range(len(g_hi)))
        _, c2, _, _ = _unify_1d_curves(
            ref_lo_col,
            surf_lo.exact_u_knots,
            surf_lo.u_degree,
            col,
            surf_hi.exact_u_knots,
            surf_hi.u_degree,
        )
        u_hi_cols.append(c2)

    nu = len(u_lo_cols[0])
    # Transpose to u-rows and unify along v.
    lo_rows_pre = [
        tuple(u_lo_cols[j][i] for j in range(len(u_lo_cols))) for i in range(nu)
    ]
    hi_rows_pre = [
        tuple(u_hi_cols[j][i] for j in range(len(u_hi_cols))) for i in range(nu)
    ]
    lo_rows: list[tuple[tuple[Fraction, ...], ...]] = []
    hi_rows: list[tuple[tuple[Fraction, ...], ...]] = []
    vk_shared = surf_lo.exact_v_knots
    vdeg_shared = max(surf_lo.v_degree, surf_hi.v_degree)
    for i in range(nu):
        r1, r2, vk_shared, vdeg_shared = _unify_1d_curves(
            lo_rows_pre[i],
            surf_lo.exact_v_knots,
            surf_lo.v_degree,
            hi_rows_pre[i],
            surf_hi.exact_v_knots,
            surf_hi.v_degree,
        )
        lo_rows.append(r1)
        hi_rows.append(r2)

    def from_hom_rows(
        rows: list[tuple[tuple[Fraction, ...], ...]],
    ) -> BSplineSurfacePatch:
        nv = len(rows[0])
        pts_n = np.empty((nu, nv, 3), dtype=np.float64)
        wts_n = np.empty((nu, nv), dtype=np.float64)
        for i in range(nu):
            for j in range(nv):
                h = rows[i][j]
                w = h[3]
                pts_n[i, j] = [float(h[0] / w), float(h[1] / w), float(h[2] / w)]
                wts_n[i, j] = float(w)
        return BSplineSurfacePatch(
            pts_n,
            wts_n,
            np.asarray([float(k) for k in uk_shared], dtype=np.float64),
            np.asarray([float(k) for k in vk_shared], dtype=np.float64),
            udeg_shared,
            vdeg_shared,
            exact_u_knots=uk_shared,
            exact_v_knots=vk_shared,
        )

    return from_hom_rows(lo_rows), from_hom_rows(hi_rows)


def _bspline_corner_exact(patch: BSplineSurfacePatch, i: int, j: int, /) -> _ExactVec3:
    p = patch.exact_control_points[i][j]
    return (
        _exact_scalar_fraction(p[0]),
        _exact_scalar_fraction(p[1]),
        _exact_scalar_fraction(p[2]),
    )


def _hom_boundaries_coincide(
    a: tuple[_ExactVec, ...],
    b: tuple[_ExactVec, ...],
    /,
) -> bool:
    if len(a) != len(b):
        return False
    if a == b:
        return True
    pts_a = np.asarray(
        [(float(r[0] / r[3]), float(r[1] / r[3]), float(r[2] / r[3])) for r in a],
        dtype=np.float64,
    )
    pts_b = np.asarray(
        [(float(r[0] / r[3]), float(r[1] / r[3]), float(r[2] / r[3])) for r in b],
        dtype=np.float64,
    )
    scale = max(1.0, float(np.linalg.norm(np.ptp(pts_a, axis=0))))
    return float(np.max(np.linalg.norm(pts_a - pts_b, axis=-1))) <= 1.0e-10 * scale


def _assemble_thickened_bspline_solid(
    surf_lo: BSplineSurfacePatch,
    surf_hi: BSplineSurfacePatch,
    orient: int,
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
    u_closed: bool = False,
    v_closed: bool = False,
) -> tuple[BRepModel | None, frozenset[int], str]:
    """Assemble 2 compatible BSplineSurfacePatch faces + boundary walls (welding periodic seams)."""
    s_lo, s_hi = _unify_bspline_surfaces_pair(surf_lo, surf_hi)
    (u0, v0), (u1, v1) = s_lo.parameter_domain
    uv_box = np.asarray(((u0, v0), (u1, v1)), dtype=np.float64)

    lo_south, uk, udeg = _exact_surface_boundary_hom(s_lo, 1, 0)
    lo_north, _, _ = _exact_surface_boundary_hom(s_lo, 1, 1)
    lo_west, vk, vdeg = _exact_surface_boundary_hom(s_lo, 0, 0)
    lo_east, _, _ = _exact_surface_boundary_hom(s_lo, 0, 1)

    hi_south, _, _ = _exact_surface_boundary_hom(s_hi, 1, 0)
    hi_north, _, _ = _exact_surface_boundary_hom(s_hi, 1, 1)
    hi_west, _, _ = _exact_surface_boundary_hom(s_hi, 0, 0)
    hi_east, _, _ = _exact_surface_boundary_hom(s_hi, 0, 1)

    if u_closed and (
        not _hom_boundaries_coincide(lo_west, lo_east)
        or not _hom_boundaries_coincide(hi_west, hi_east)
    ):
        return (
            None,
            frozenset(),
            "Offset B-spline surface opened across periodic u-seam (non-C1 seam cannot be closed).",
        )
    if v_closed and (
        not _hom_boundaries_coincide(lo_south, lo_north)
        or not _hom_boundaries_coincide(hi_south, hi_north)
    ):
        return (
            None,
            frozenset(),
            "Offset B-spline surface opened across periodic v-seam (non-C1 seam cannot be closed).",
        )

    builder = _Builder()
    c_lo = tuple(
        _bspline_corner_exact(s_lo, i, j) for i, j in ((0, 0), (-1, 0), (-1, -1), (0, -1))
    )
    c_hi = tuple(
        _bspline_corner_exact(s_hi, i, j) for i, j in ((0, 0), (-1, 0), (-1, -1), (0, -1))
    )
    v_lo_0 = builder.vertex(
        (float(c_lo[0][0]), float(c_lo[0][1]), float(c_lo[0][2])), exact_point=c_lo[0]
    )
    v_lo_1 = (
        v_lo_0
        if u_closed
        else builder.vertex(
            (float(c_lo[1][0]), float(c_lo[1][1]), float(c_lo[1][2])), exact_point=c_lo[1]
        )
    )
    v_lo_3 = (
        v_lo_0
        if v_closed
        else builder.vertex(
            (float(c_lo[3][0]), float(c_lo[3][1]), float(c_lo[3][2])), exact_point=c_lo[3]
        )
    )
    v_lo_2 = (
        v_lo_3
        if u_closed
        else (
            v_lo_1
            if v_closed
            else builder.vertex(
                (float(c_lo[2][0]), float(c_lo[2][1]), float(c_lo[2][2])),
                exact_point=c_lo[2],
            )
        )
    )
    v_lo = (v_lo_0, v_lo_1, v_lo_2, v_lo_3)

    v_hi_0 = builder.vertex(
        (float(c_hi[0][0]), float(c_hi[0][1]), float(c_hi[0][2])), exact_point=c_hi[0]
    )
    v_hi_1 = (
        v_hi_0
        if u_closed
        else builder.vertex(
            (float(c_hi[1][0]), float(c_hi[1][1]), float(c_hi[1][2])), exact_point=c_hi[1]
        )
    )
    v_hi_3 = (
        v_hi_0
        if v_closed
        else builder.vertex(
            (float(c_hi[3][0]), float(c_hi[3][1]), float(c_hi[3][2])), exact_point=c_hi[3]
        )
    )
    v_hi_2 = (
        v_hi_3
        if u_closed
        else (
            v_hi_1
            if v_closed
            else builder.vertex(
                (float(c_hi[2][0]), float(c_hi[2][1]), float(c_hi[2][2])),
                exact_point=c_hi[2],
            )
        )
    )
    v_hi = (v_hi_0, v_hi_1, v_hi_2, v_hi_3)

    e_lo_south = builder.edge(
        _bspline_curve_from_hom(lo_south, uk, udeg), u0, u1, v_lo[0], v_lo[1]
    )
    e_lo_north = (
        e_lo_south
        if v_closed
        else builder.edge(
            _bspline_curve_from_hom(lo_north, uk, udeg), u0, u1, v_lo[3], v_lo[2]
        )
    )
    e_lo_west = builder.edge(
        _bspline_curve_from_hom(lo_west, vk, vdeg), v0, v1, v_lo[0], v_lo[3]
    )
    e_lo_east = (
        e_lo_west
        if u_closed
        else builder.edge(
            _bspline_curve_from_hom(lo_east, vk, vdeg), v0, v1, v_lo[1], v_lo[2]
        )
    )
    lo_edges = (e_lo_south, e_lo_east, e_lo_north, e_lo_west)

    e_hi_south = builder.edge(
        _bspline_curve_from_hom(hi_south, uk, udeg), u0, u1, v_hi[0], v_hi[1]
    )
    e_hi_north = (
        e_hi_south
        if v_closed
        else builder.edge(
            _bspline_curve_from_hom(hi_north, uk, udeg), u0, u1, v_hi[3], v_hi[2]
        )
    )
    e_hi_west = builder.edge(
        _bspline_curve_from_hom(hi_west, vk, vdeg), v0, v1, v_hi[0], v_hi[3]
    )
    e_hi_east = (
        e_hi_west
        if u_closed
        else builder.edge(
            _bspline_curve_from_hom(hi_east, vk, vdeg), v0, v1, v_hi[1], v_hi[2]
        )
    )
    hi_edges = (e_hi_south, e_hi_east, e_hi_north, e_hi_west)

    pc_uv = (
        LineCurve((0.0, v0), (1.0, 0.0)),
        LineCurve((u1, 0.0), (0.0, 1.0)),
        LineCurve((0.0, v1), (1.0, 0.0)),
        LineCurve((u0, 0.0), (0.0, 1.0)),
    )
    for face_patch, face_orient, face_tag, edges in (
        (s_lo, -orient, "thicken_bottom", lo_edges),
        (s_hi, orient, "thicken_top", hi_edges),
    ):
        builder.face(
            face_patch,
            uv_box,
            face_orient,
            face_tag,
            [
                [
                    builder.coedge(edges[0], 1, pc_uv[0]),
                    builder.coedge(edges[1], 1, pc_uv[1]),
                    builder.coedge(edges[2], -1, pc_uv[2]),
                    builder.coedge(edges[3], -1, pc_uv[3]),
                ]
            ],
        )

    created_walls: list[int] = []
    if not (u_closed and v_closed):
        ev0 = builder.edge(ExactLineCurve(c_lo[0], c_hi[0]), 0.0, 1.0, v_lo[0], v_hi[0])
        ev1 = (
            ev0
            if u_closed
            else builder.edge(
                ExactLineCurve(c_lo[1], c_hi[1]), 0.0, 1.0, v_lo[1], v_hi[1]
            )
        )
        ev3 = (
            ev0
            if v_closed
            else builder.edge(
                ExactLineCurve(c_lo[3], c_hi[3]), 0.0, 1.0, v_lo[3], v_hi[3]
            )
        )
        ev2 = (
            ev3
            if u_closed
            else (
                ev1
                if v_closed
                else builder.edge(
                    ExactLineCurve(c_lo[2], c_hi[2]), 0.0, 1.0, v_lo[2], v_hi[2]
                )
            )
        )
        u_box = np.asarray(((u0, 0.0), (u1, 1.0)), dtype=np.float64)
        v_box = np.asarray(((v0, 0.0), (v1, 1.0)), dtype=np.float64)
        pc_bot = LineCurve((0.0, 0.0), (1.0, 0.0))
        pc_top = LineCurve((0.0, 1.0), (1.0, 0.0))
        active_walls: list[
            tuple[
                str,
                BSplineSurfacePatch,
                np.ndarray,
                int,
                int,
                int,
                int,
                int,
                LineCurve,
                LineCurve,
            ]
        ] = []
        if not v_closed:
            active_walls.append(
                (
                    "south",
                    _ruled_wall_patch_from_hom(lo_south, hi_south, uk, udeg),
                    u_box,
                    orient,
                    lo_edges[0],
                    hi_edges[0],
                    ev1,
                    ev0,
                    LineCurve((u1, 0.0), (0.0, 1.0)),
                    LineCurve((u0, 0.0), (0.0, 1.0)),
                )
            )
            active_walls.append(
                (
                    "north",
                    _ruled_wall_patch_from_hom(lo_north, hi_north, uk, udeg),
                    u_box,
                    -orient,
                    lo_edges[2],
                    hi_edges[2],
                    ev2,
                    ev3,
                    LineCurve((u1, 0.0), (0.0, 1.0)),
                    LineCurve((u0, 0.0), (0.0, 1.0)),
                )
            )
        if not u_closed:
            active_walls.append(
                (
                    "east",
                    _ruled_wall_patch_from_hom(lo_east, hi_east, vk, vdeg),
                    v_box,
                    orient,
                    lo_edges[1],
                    hi_edges[1],
                    ev2,
                    ev1,
                    LineCurve((v1, 0.0), (0.0, 1.0)),
                    LineCurve((v0, 0.0), (0.0, 1.0)),
                )
            )
            active_walls.append(
                (
                    "west",
                    _ruled_wall_patch_from_hom(lo_west, hi_west, vk, vdeg),
                    v_box,
                    -orient,
                    lo_edges[3],
                    hi_edges[3],
                    ev3,
                    ev0,
                    LineCurve((v1, 0.0), (0.0, 1.0)),
                    LineCurve((v0, 0.0), (0.0, 1.0)),
                )
            )
        for (
            w_name,
            w_patch,
            w_box,
            w_orient,
            e_lo,
            e_hi,
            e_right,
            e_left,
            pc_r,
            pc_l,
        ) in active_walls:
            ok, _, reason = certify_surface_regularity(w_patch)
            if not ok:
                return (
                    None,
                    frozenset(),
                    f"Thickened B-spline {w_name} wall regularity failed: {reason}",
                )
            wf = builder.face(
                w_patch,
                w_box,
                w_orient,
                f"thicken_wall_{w_name}",
                [
                    [
                        builder.coedge(e_lo, 1, pc_bot),
                        builder.coedge(e_right, 1, pc_r),
                        builder.coedge(e_hi, -1, pc_top),
                        builder.coedge(e_left, -1, pc_l),
                    ]
                ],
            )
            created_walls.append(wf)
        shell_faces: tuple[tuple[int, ...], ...] | None = None
        shell_orients: tuple[tuple[int, ...], ...] | None = None
        solid_shells: tuple[tuple[int, ...], ...] | None = None
    else:
        shell_faces = ((1,), (0,))
        shell_orients = ((1,), (1,))
        solid_shells = ((0, 1),)

    geom, patches, bounds, orients, tags, trims = builder.geometry(
        solid=True,
        shell_faces=shell_faces,
        shell_orientations=shell_orients,
        solid_shells=solid_shells,
    )
    model = assemble_brep_model(
        geom,
        patches,
        bounds,
        orients,
        tags,
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        trim_domains=trims,
    )
    return model, frozenset(created_walls), ""


def _build_certified_bspline_offset(
    patch: BSplineSurfacePatch,
    orient: int,
    dist: float,
    approximation: CertifiedApproximationPolicy,
    deg_u: int,
    deg_v: int,
    /,
) -> tuple[BSplineSurfacePatch | None, float, float, float, str]:
    if dist == 0.0:
        ok, j_b, msg = certify_surface_regularity(patch)
        if not ok:
            return None, float("inf"), float("inf"), 0.0, msg
        return patch, 0.0, 0.0, j_b, ""
    u_sp = max(2, len(set(patch.exact_u_knots)) - 1)
    v_sp = max(2, len(set(patch.exact_v_knots)) - 1)
    last_pos = float("inf")
    last_ang = float("inf")
    while u_sp <= approximation.max_spans and v_sp <= approximation.max_spans:
        cand = _fit_offset_bspline_surface(patch, orient, dist, u_sp, v_sp, deg_u, deg_v)
        ok_bounds, pos_b, ang_b = _certify_offset_approximation_bounds(
            patch,
            cand,
            orient,
            dist,
            approximation.position_tolerance,
            approximation.angular_tolerance,
        )
        last_pos, last_ang = pos_b, ang_b
        if ok_bounds:
            ok_reg, j_cand, reg_msg = certify_surface_regularity(cand)
            if ok_reg:
                return cand, pos_b, ang_b, j_cand, ""
            return None, pos_b, ang_b, 0.0, reg_msg
        if u_sp * 2 > approximation.max_spans or v_sp * 2 > approximation.max_spans:
            break
        u_sp *= 2
        v_sp *= 2
    return (
        None,
        last_pos,
        last_ang,
        0.0,
        f"Offset B-spline approximation could not meet tolerances within max_spans={approximation.max_spans} "
        f"(position_bound={last_pos:.3e}, angular_bound={last_ang:.3e}).",
    )


def _bspline_thicken_unresolved(
    sheet: BRepModel,
    thickness: float,
    direction: ShellDirection,
    policy_id: str,
    pos_bound: float,
    ang_bound: float,
    reason: str,
    /,
) -> BRepThickenResult:
    ev = CertifiedApproximationEvidence(
        status="unresolved",
        operation="brep_thicken",
        source_revisions=(sheet.source_revision,),
        target_revision="",
        policy_id=policy_id,
        position_bound=pos_bound if isfinite(pos_bound) else 0.0,
        angular_bound=ang_bound if isfinite(ang_bound) else 0.0,
        minimum_jacobian_lower_bound=0.0,
        regularity_certified=False,
        non_self_intersection_certified=False,
        reason=reason,
    )
    return _thicken_refusal(
        sheet, thickness, direction, "unresolved", reason, evidence=ev
    )


def _thicken_bspline_sheet(
    sheet: BRepModel,
    patch: BSplineSurfacePatch,
    thickness: float,
    direction: ShellDirection,
    approximation: CertifiedApproximationPolicy | None,
    /,
    *,
    source_id: str,
    tessellation: BRepTessellationPolicy | None,
) -> BRepThickenResult:
    """Thicken a BSplineSurfacePatch sheet with certified curvature, embedding & bounds."""
    bounds = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
    domain = patch.parameter_domain
    if (
        abs(float(bounds[0, 0]) - domain[0][0]) > 1.0e-12
        or abs(float(bounds[0, 1]) - domain[0][1]) > 1.0e-12
        or abs(float(bounds[1, 0]) - domain[1][0]) > 1.0e-12
        or abs(float(bounds[1, 1]) - domain[1][1]) > 1.0e-12
        or not _is_untrimmed_rectangular_face(sheet, 0, bounds)
    ):
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "BSplineSurfacePatch thickening requires a full-domain untrimmed B-spline sheet without holes.",
        )

    orient = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
    d_lo, d_hi = _signed_offset_bounds(thickness, direction)
    max_abs_d = max(abs(d_lo), abs(d_hi))

    if approximation is None:
        return _thicken_refusal(
            sheet,
            thickness,
            direction,
            "unsupported",
            "Thickening a curved BSplineSurfacePatch requires an explicit CertifiedApproximationPolicy.",
        )
    if approximation.mode == "exact_only":
        ev = CertifiedApproximationEvidence(
            status="refused",
            operation="brep_thicken",
            source_revisions=(sheet.source_revision,),
            target_revision="",
            policy_id=approximation.policy_id,
            position_bound=0.0,
            angular_bound=0.0,
            regularity_certified=False,
            reason="Policy mode 'exact_only' refuses curved B-spline offset approximation.",
        )
        return _thicken_refusal(
            sheet, thickness, direction, "unsupported", ev.reason, evidence=ev
        )

    reg_ok, j_lower, kappa_max, reg_reason = _certify_bspline_offset_regularity(
        patch, orient, max_abs_d
    )
    if not reg_ok:
        return _bspline_thicken_unresolved(
            sheet, thickness, direction, approximation.policy_id, 0.0, 0.0, reg_reason
        )

    deg_u = min(max(3, patch.u_degree), approximation.max_degree)
    deg_v = min(max(3, patch.v_degree), approximation.max_degree)
    s_lo, pos_lo, ang_lo, j_lo, err_lo = _build_certified_bspline_offset(
        patch, orient, d_lo, approximation, deg_u, deg_v
    )
    if s_lo is None:
        return _bspline_thicken_unresolved(
            sheet, thickness, direction, approximation.policy_id, pos_lo, ang_lo, err_lo
        )
    s_hi, pos_hi, ang_hi, j_hi, err_hi = _build_certified_bspline_offset(
        patch, orient, d_hi, approximation, deg_u, deg_v
    )
    if s_hi is None:
        return _bspline_thicken_unresolved(
            sheet, thickness, direction, approximation.policy_id, pos_hi, ang_hi, err_hi
        )

    base_south, _, _ = _exact_surface_boundary_hom(patch, 1, 0)
    base_north, _, _ = _exact_surface_boundary_hom(patch, 1, 1)
    base_west, _, _ = _exact_surface_boundary_hom(patch, 0, 0)
    base_east, _, _ = _exact_surface_boundary_hom(patch, 0, 1)
    u_closed = _hom_boundaries_coincide(base_west, base_east)
    v_closed = _hom_boundaries_coincide(base_south, base_north)

    # Global non-self-intersection proof across s_lo, s_hi, and (s_lo vs s_hi).
    nsi_lo_ok, nsi_lo_conf, nsi_lo_msg = certify_bspline_patches_embedding(
        (s_lo,), closed_u=u_closed, closed_v=v_closed, strip_chain=False
    )
    if nsi_lo_conf:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            f"Lower offset surface self-intersects globally: {nsi_lo_msg}",
        )
    nsi_hi_ok, nsi_hi_conf, nsi_hi_msg = certify_bspline_patches_embedding(
        (s_hi,), closed_u=u_closed, closed_v=v_closed, strip_chain=False
    )
    if nsi_hi_conf:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            f"Upper offset surface self-intersects globally: {nsi_hi_msg}",
        )
    nsi_pair_ok, nsi_pair_conf, nsi_pair_msg = certify_bspline_patches_embedding(
        (s_lo, s_hi), closed_u=u_closed, closed_v=v_closed, strip_chain=False
    )
    if nsi_pair_conf:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            f"Opposite offset surfaces intersect globally: {nsi_pair_msg}",
        )
    nsi_ok = nsi_lo_ok and nsi_hi_ok and nsi_pair_ok

    solid, created_walls, asm_err = _assemble_thickened_bspline_solid(
        s_lo,
        s_hi,
        orient,
        coordinate_contract=sheet.coordinate_contract,
        source_id=source_id,
        tessellation=tessellation,
        u_closed=u_closed,
        v_closed=v_closed,
    )
    if solid is None:
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            asm_err,
        )

    evidence = CertifiedApproximationEvidence(
        status="certified",
        operation="brep_thicken",
        source_revisions=(sheet.source_revision,),
        target_revision=solid.source_revision,
        policy_id=approximation.policy_id,
        position_bound=max(pos_lo, pos_hi),
        angular_bound=max(ang_lo, ang_hi),
        minimum_jacobian_lower_bound=min(j_lower, j_lo, j_hi),
        regularity_certified=True,
        non_self_intersection_certified=nsi_ok,
        differentiable_fixed_topology=True,
        reason=(
            f"certified B-spline sheet thickening (|d|*kappa_max <= {max_abs_d * kappa_max:.4g} < 1)"
        ),
    )
    if not evidence.within_policy(approximation):
        return _bspline_thicken_unresolved(
            sheet,
            thickness,
            direction,
            approximation.policy_id,
            max(pos_lo, pos_hi),
            max(ang_lo, ang_hi),
            "Thickened B-spline approximation evidence does not satisfy all policy tolerances or proofs.",
        )
    graph = _build_association_graph(
        sheet,
        solid,
        operation="thicken",
        face_map={0: [0, 1]},
        include_solid_pair=False,
        created_target_faces=created_walls,
    )
    return BRepThickenResult(
        status="certified",
        reason=evidence.reason,
        source_model_id=sheet.source_revision,
        thickness=thickness,
        direction=direction,
        model=solid,
        evidence=evidence,
        association_graph=graph,
    )


# ---------------------------------------------------------------------------
# Public API 2: brep_thicken


@checked
def brep_thicken(
    sheet: BRepModel,
    thickness: float,
    /,
    *,
    direction: ShellDirection = "outward",
    approximation: CertifiedApproximationPolicy | None = None,
    tessellation: BRepTessellationPolicy | None = None,
    source_id: str = "native-thicken",
) -> BRepThickenResult:
    """Thicken an open sheet B-Rep (planar, analytic curved, or BSpline) into a closed solid."""
    direction_ = parse(direction, ShellDirection, "thicken.direction")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("brep_thicken.source_id must be a non-empty string.")
    thickness_ = _validate_finite_real(thickness, "brep_thicken.thickness")
    if thickness_ <= 0.0:
        return _thicken_refusal(
            sheet,
            thickness_,
            direction_,
            "unresolved",
            f"brep_thicken requires positive finite thickness; got {thickness_!r}.",
        )
    if sheet.topology.num_solids > 0:
        return _thicken_refusal(
            sheet,
            thickness_,
            direction_,
            "unsupported",
            "brep_thicken requires an open sheet BRepModel; use brep_shell for closed solids.",
        )
    if len(sheet.patches) != 1:
        return _thicken_refusal(
            sheet,
            thickness_,
            direction_,
            "unsupported",
            "brep_thicken currently supports single-face open sheet BRepModels.",
        )

    patch = sheet.patches[0]
    if isinstance(patch, PlanePatch):
        return _thicken_planar_sheet(
            sheet,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, CylinderPatch):
        return _thicken_cylinder_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, ConePatch):
        return _thicken_cone_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, SpherePatch):
        return _thicken_sphere_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, TorusPatch):
        return _thicken_torus_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            source_id=source_id,
            tessellation=tessellation,
        )
    if isinstance(patch, RevolutionSurface):
        witness = _quadric_witness_for_face(sheet, 0)
        if (
            witness is not None
            and witness.family == "cylinder"
            and witness.radius_exact is not None
            and witness.origin_exact is not None
            and witness.axial_origin_exact is not None
            and witness.axial_direction_exact is not None
        ):
            origin = np.asarray(
                tuple(float(v) for v in witness.origin_exact), dtype=np.float64
            )
            axis = np.asarray(
                tuple(float(v) for v in witness.axis_exact), dtype=np.float64
            )
            axis = axis / float(binary64_norm(axis))
            e1 = np.asarray(
                tuple(float(v) for v in witness.radial_axis_exact), dtype=np.float64
            )
            e2 = np.asarray(
                tuple(float(v) for v in witness.second_radial_axis_exact),
                dtype=np.float64,
            )
            e1 = e1 / float(binary64_norm(e1))
            e2 = e2 / float(binary64_norm(e2))
            bounds_rev = np.asarray(sheet.parameter_bounds[0], dtype=np.float64)
            u0_r, u1_r = float(bounds_rev[0, 0]), float(bounds_rev[1, 0])
            t0_r, t1_r = (float(v) for v in witness.profile_parameter_interval)
            a0_r = float(witness.axial_origin_exact)
            ad_r = float(witness.axial_direction_exact)
            if ad_r != 0.0:
                z_a, z_b = a0_r + t0_r * ad_r, a0_r + t1_r * ad_r
                z_lo_r, z_hi_r = (z_a, z_b) if z_a <= z_b else (z_b, z_a)
                orient_r = int(np.asarray(sheet.orientation, dtype=np.float64)[0])
                frame_det_r = float(np.dot(np.cross(e1, e2), axis))
                gen_sign_r = 1 if ad_r > 0.0 else -1
                norm_sign_r = orient_r * (1 if frame_det_r >= 0.0 else -1) * gen_sign_r
                cyl = CylinderPatch(origin, e1, e2, axis, float(witness.radius_exact))
                return _thicken_cylinder_sheet(
                    sheet,
                    cyl,
                    thickness_,
                    direction_,
                    source_id=source_id,
                    tessellation=tessellation,
                    uv_override=(u0_r, u1_r, z_lo_r, z_hi_r),
                    normal_sign_override=norm_sign_r,
                )
    if isinstance(patch, BSplineSurfacePatch):
        return _thicken_bspline_sheet(
            sheet,
            patch,
            thickness_,
            direction_,
            approximation,
            source_id=source_id,
            tessellation=tessellation,
        )

    return _thicken_refusal(
        sheet,
        thickness_,
        direction_,
        "unsupported",
        f"brep_thicken does not support sheet surface family {type(patch).__name__}.",
    )


__all__ = [
    "BRepShellResult",
    "BRepThickenResult",
    "ShellCornerMode",
    "ShellDirection",
    "ShellThickenStatus",
    "brep_shell",
    "brep_thicken",
]
