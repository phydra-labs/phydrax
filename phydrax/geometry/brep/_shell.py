#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified 3D B-Rep shelling for planar, rounded-box, and axisymmetric solids."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import atan2, comb, isfinite, isqrt, pi, sqrt, tan
from numbers import Real
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...discretization._exact_algebraic_geometry import ExactScalar
from ...linalg._exact import determinant_exact
from ...typing import checked, parse
from .._bernstein_interval import (
    iv_vec3_add,
    iv_vec3_const,
    iv_vec3_dot,
    iv_vec3_scale,
    siv_add,
    siv_div_pos,
    siv_mul,
    siv_sqrt_nonneg,
    siv_sub,
)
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
from ._bspline_ops import bspline_basis_row
from ._certified_approximation import (
    CertifiedApproximationEvidence,
    CertifiedApproximationPolicy,
)
from ._constructors import (
    _axial_plane,
    _Builder,
    assemble_brep_model,
    brep_revolution,
    brep_sphere,
    brep_torus,
    BRepTessellationPolicy,
    PlanarProfile,
    ProfileArc,
    ProfileLine,
    ProfileLoop,
    ProfileSegment,
)
from ._edge_classification import brep_edge_classification
from ._model import BRepEntityId, BRepGeometry, BRepModel
from ._offset_bspline_certify import (
    _exact_scalar_fraction,
    _ExactVec,
    _ExactVec3,
    _ONE,
    _ZERO,
)
from ._offset_rounding import publish_endpoint_rounding, rounding_norm
from ._partition import _entity_text, cad_revision_from_brep_model
from ._patches import (
    AbstractCurve,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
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

type _Plane = tuple[_ExactVec, Fraction]
type _Box = tuple[tuple[Fraction, Fraction], ...]

_TWO_PI = 2.0 * pi
_EXACT_SHELL_POLICY_ID = canonical_fingerprint({"kind": "exact-native-shell"})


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
    # in unresolved_source_ids/unresolved_target_ids so they resolve as unresolved rather than falsely deleted or created.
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
        u_iv = iv_vec3_add(iv_vec3_const(u0_f), iv_vec3_scale(s_iv, iv_vec3_const(du_f)))
        v_iv = iv_vec3_add(iv_vec3_const(v0_f), iv_vec3_scale(s_iv, iv_vec3_const(dv_f)))
        w_iv = iv_vec3_add(iv_vec3_const(w0_f), iv_vec3_scale(s_iv, iv_vec3_const(dw_f)))
        uu_iv = iv_vec3_dot(u_iv, u_iv)
        uv_iv = iv_vec3_dot(u_iv, v_iv)
        vv_iv = iv_vec3_dot(v_iv, v_iv)
        det_iv = siv_sub(siv_mul(uu_iv, vv_iv), siv_mul(uv_iv, uv_iv))
        if det_iv[0] <= 0.0:
            return True
        uw_iv = iv_vec3_dot(u_iv, w_iv)
        vw_iv = iv_vec3_dot(v_iv, w_iv)
        sn_iv = siv_sub(siv_mul(uv_iv, vw_iv), siv_mul(vv_iv, uw_iv))
        tn_iv = siv_sub(siv_mul(uu_iv, vw_iv), siv_mul(uv_iv, uw_iv))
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
    r_lo = siv_sqrt_nonneg((fraction_down(r2_min), fraction_up(r2_min)))[0]
    r_hi = siv_sqrt_nonneg((fraction_down(r2_max), fraction_up(r2_max)))[1]
    denom_rad = siv_add((r_lo, r_lo), (1.0, 1.0))
    unit_rad_ub = siv_div_pos(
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
    c_sq = siv_add(
        siv_add(
            siv_mul((cx_hi, cx_hi), (cx_hi, cx_hi)),
            siv_mul((cy_hi, cy_hi), (cy_hi, cy_hi)),
        ),
        siv_mul((cz_hi, cz_hi), (cz_hi, cz_hi)),
    )
    c_hi = siv_sqrt_nonneg(c_sq)[1]
    ang_ub = float(np.nextafter(atan2(c_hi, ndp_lo), np.inf))
    unit_jac_lb = siv_div_pos((ndp_lo, ndp_lo), (r_hi, r_hi))[0]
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
        [bspline_basis_row(knots, deg, deg + 1, float(u)) for u in nodes.tolist()],
        axis=0,
    )
    tangents = np.tan(0.25 * pi * nodes)
    tangents[0], tangents[-1] = 0.0, 1.0
    aa, bb = np.meshgrid(tangents, tangents, indexing="ij")
    inv_r = 1.0 / np.sqrt(1.0 + aa * aa + bb * bb)
    samp_x = np.stack((inv_r, aa * inv_r, bb * inv_r), axis=-1)
    n_pts = deg + 1
    tmp_x = np.linalg.solve(mat, samp_x.reshape((n_pts, n_pts * 3))).reshape(
        (n_pts, n_pts, 3)
    )
    ctrl_x = np.empty((n_pts, n_pts, 3), dtype=np.float64)
    for i in range(n_pts):
        ctrl_x[i] = np.linalg.solve(mat, tmp_x[i])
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
    pos_bound = siv_mul((r_f, r_f), (unit_rad_ub, unit_rad_ub))[1]
    jac_lb = siv_mul(siv_mul((r_f, r_f), (r_f, r_f)), (unit_jac_lb, unit_jac_lb))[0]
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

    # Case 1: zero removed faces produce a watertight two-shell closed cavity solid.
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

    # Case 2: open cup (one cap kept), open-bottom cone, or open pipe (zero caps kept).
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
        # True apex cone with bottom cap removed produces a hollow cone with sharp inner and outer apices.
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
    approximation_policy: CertifiedApproximationPolicy | None,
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
        if approximation_policy is not None and approximation_policy.mode == "exact_only":
            refusal_ev = CertifiedApproximationEvidence(
                status="refused",
                operation="brep_shell",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=approximation_policy.policy_id,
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
            6
            if approximation_policy is None
            else min(10, max(2, approximation_policy.max_degree))
        )
        start_deg = min(6, max_deg)
        chosen_deg = start_deg
        if approximation_policy is not None:
            for cand_deg in range(start_deg, max_deg + 1):
                _, u_rad, u_ang, u_jac = _equiangular_unit_octant_certified(cand_deg)
                p_b = siv_mul((d_hi_f, d_hi_f), (u_rad, u_rad))[1]
                chosen_deg = cand_deg
                if (
                    u_jac > 0.0
                    and p_b <= approximation_policy.position_tolerance
                    and (
                        approximation_policy.required_continuity == "G0"
                        or u_ang <= approximation_policy.angular_tolerance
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
            _EXACT_SHELL_POLICY_ID
            if approximation_policy is None
            else approximation_policy.policy_id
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
        if approximation_policy is not None and not ev.within_policy(
            approximation_policy
        ):
            ev_unres = CertifiedApproximationEvidence(
                status="unresolved",
                operation="brep_shell",
                source_revisions=(model.source_revision,),
                target_revision="",
                policy_id=approximation_policy.policy_id,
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

    # Sharp intersection planar shelling for inward, outward, symmetric, and per-face thickness.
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
    approximation_policy: CertifiedApproximationPolicy | None = None,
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
            approximation_policy,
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


__all__ = [
    "BRepShellResult",
    "ShellCornerMode",
    "ShellDirection",
    "ShellThickenStatus",
    "brep_shell",
]
