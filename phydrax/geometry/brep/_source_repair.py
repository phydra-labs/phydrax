#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Explicit, certified completion and repair of external B-Rep source data.

The operation is a geometry-changing opt-in.  It selects and certifies a
bounded completion of the authored incidence and chart sheets, rather than
asserting that an originally gapped trim already described a closed region.
The input model and its import report remain unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter
from numbers import Real
from typing import final, TYPE_CHECKING

import equinox as eqx

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg._hermitian_spectral import fraction_sqrt_interval
from ._model import (
    _certify_edge_face_gap_bounds,
    _validate_degenerate_coedge_poles,
    BRepEntityId,
    BRepModel,
)


if TYPE_CHECKING:
    from ...interchange._step_repair import BRepHealingEvidence, StepHealingPolicy


@dataclass(frozen=True, slots=True)
class BRepSourceRepairResult:
    """Repaired source and evidence for its explicit trim interpretation.

    Displacement bounds refer to the declared completed interpretation, not to
    an asserted filled region of the unmodified, potentially gapped source.
    Connector bounds additionally quantify its departure from authored uses.
    """

    model: BRepModel
    source_revision: str
    target_revision: str
    max_displacement: float
    certificate_id: str
    solid_map: dict[BRepEntityId, BRepEntityId]
    face_map: dict[BRepEntityId, BRepEntityId]
    edge_map: dict[BRepEntityId, BRepEntityId]
    vertex_map: dict[BRepEntityId, BRepEntityId]
    changes_interpretation: bool
    completion_semantics: str
    completion_connector_bound: float
    face_source_to_target_bound: float
    face_target_to_source_bound: float
    completion_evidence: object


def _upper_float(value: Fraction, /) -> float:
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("A repair displacement bound is not finite.") from error
    if not isfinite(number):
        raise ValueError("A repair displacement bound is not finite.")
    return nextafter(number, inf) if Fraction.from_float(number) < value else number


def _occurrence_scale(model: BRepModel, /) -> Fraction:
    """Bound all exact occurrence linear maps, including the definition itself."""
    scale = Fraction(1)
    for occurrence in model.geometry.assembly_graph.iter_occurrences():
        matrix = occurrence.placement.matrix
        gram = tuple(
            tuple(
                sum((matrix[k][i] * matrix[k][j] for k in range(3)), Fraction(0))
                for j in range(3)
            )
            for i in range(3)
        )
        squared = max(sum((abs(value) for value in row), Fraction(0)) for row in gram)
        scale = max(scale, fraction_sqrt_interval(squared)[1])
    return scale


def _require_exact_closed(model: BRepModel, /) -> None:
    geometry = model.geometry
    if not geometry.solid_shells or geometry.edge_vertex_gap_bounds is not None:
        raise ValueError("A repaired source must have exactly incident closed solids.")
    _validate_degenerate_coedge_poles(geometry, model.patches)
    gaps = _certify_edge_face_gap_bounds(
        geometry,
        model.patches,
        parameter_bounds=model.parameter_bounds,
        exact_unsupported=True,
        certified_degenerate_coedges=True,
    )
    if gaps is None or any(gap != 0.0 for gap in gaps):
        raise ValueError("Repaired coedges require exact full-range surface incidence.")
    for shells in geometry.solid_shells:
        for shell in shells:
            uses: dict[int, list[int]] = defaultdict(list)
            for face, orientation in zip(
                geometry.shell_faces[shell],
                geometry.shell_orientations[shell],
                strict=True,
            ):
                for loop in geometry.face_loops[face]:
                    for coedge in loop:
                        uses[geometry.coedge_edges[coedge]].append(
                            orientation
                            * int(model.orientation[face])
                            * geometry.coedge_senses[coedge]
                        )
            if not uses or any(sorted(signs) != [-1, 1] for signs in uses.values()):
                raise ValueError("Repaired shell incidence is not closed and oriented.")


def _entity_map(
    source: BRepModel, target: BRepModel, kind: str, /
) -> dict[BRepEntityId, BRepEntityId]:
    old = getattr(source, f"{kind}_ids")
    new = getattr(target, f"{kind}_ids")
    if len(old) != len(new):
        raise ValueError("Repair must preserve authored entity identities and ordering.")
    return dict(zip(old, new, strict=True))


def repair_brep_source(model: BRepModel, *, tolerance: float) -> BRepSourceRepairResult:
    """Complete authored trims and repair their source carriers within ``tolerance``.

    The explicitly selected interpretation uses the authored incidence, chart
    sheets and winding to complete supported simple closed strip and annulus
    boundaries.  Its connector and directed face bounds are recorded separately;
    neither completion nor its filled region is claimed to have been exact in
    the original source.  Ambiguous, unsupported, or unproved cases refuse
    without modifying the original model.
    """
    if not isinstance(model, BRepModel):
        raise TypeError("model must be a BRepModel.")
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
        raise TypeError("tolerance must be a finite positive real number.")
    budget_float = float(tolerance)
    if not isfinite(budget_float) or budget_float <= 0:
        raise ValueError("tolerance must be a finite positive real number.")
    budget = (
        Fraction(tolerance)
        if isinstance(tolerance, (Fraction, int))
        else Fraction.from_float(budget_float)
    )
    model.require_current()
    revision = model.source_revision

    from ._source_repair_completion import certify_source_completion
    from ._source_repair_target import build_repaired_target

    target = build_repaired_target(model)
    if not isinstance(target, BRepModel) or target.source_id != model.source_id:
        raise ValueError("Repaired source must preserve its source owner.")
    if target.source_revision == revision:
        raise ValueError("Repair did not create a new source revision.")
    source_geometry, target_geometry = model.geometry, target.geometry
    for name in (
        "edge_vertices",
        "coedge_edges",
        "coedge_senses",
        "face_loops",
        "shell_faces",
        "shell_orientations",
        "solid_shells",
    ):
        if getattr(source_geometry, name) != getattr(target_geometry, name):
            raise ValueError("Repair must preserve authored incidence and occurrences.")
    if (
        source_geometry.assembly_graph.identity_payload()
        != target_geometry.assembly_graph.identity_payload()
    ):
        raise ValueError("Repair must preserve the exact assembly occurrence graph.")
    target.require_current()
    _require_exact_closed(target)
    evidence = certify_source_completion(model, target, tolerance=budget)
    local = (
        evidence.max_vertex,
        evidence.max_edge,
        evidence.max_connector,
        evidence.face_source_to_target,
        evidence.face_target_to_source,
    )
    if any(not isinstance(value, Fraction) or value < 0 for value in local):
        raise ValueError(
            "Repair evidence must provide nonnegative exact rational bounds."
        )
    scale = _occurrence_scale(model)
    bounds = tuple(value * scale for value in local)
    achieved = max(bounds)
    if achieved > budget:
        raise ValueError("Certified source repair exceeds the displacement tolerance.")
    if Fraction.from_float(_upper_float(achieved)) > budget:
        raise ValueError(
            "The certified bound cannot be represented within the requested tolerance."
        )
    maps = tuple(
        _entity_map(model, target, kind) for kind in ("solid", "face", "edge", "vertex")
    )
    semantics = "bounded-authored-incidence: simple closed strips and annuli on certified chart sheets"
    certificate = canonical_fingerprint(
        {
            "kind": "brep-source-repair-completion",
            "source": revision,
            "target": target.source_revision,
            "tolerance": (budget.numerator, budget.denominator),
            "changes_interpretation": True,
            "semantics": semantics,
            "completion": evidence.completion_payload,
            "local_bounds": tuple(
                (value.numerator, value.denominator) for value in local
            ),
            "occurrence_scale": (scale.numerator, scale.denominator),
            "maps": tuple(
                tuple((a.index, b.index) for a, b in mapping.items()) for mapping in maps
            ),
        }
    )
    model.require_current()
    return BRepSourceRepairResult(
        target,
        revision,
        target.source_revision,
        _upper_float(achieved),
        certificate,
        maps[0],
        maps[1],
        maps[2],
        maps[3],
        True,
        semantics,
        _upper_float(bounds[2]),
        _upper_float(bounds[3]),
        _upper_float(bounds[4]),
        evidence.completion_payload,
    )


@final
class BRepRepairPolicy(StrictModule, NonTrainableState):
    """Explicit opt-in policy for displacement-bounded B-Rep model healing.

    All switches default to ``False`` and tolerances default to ``0.0`` so a
    default policy performs zero geometry changes.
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
        from ...interchange._step_repair import StepHealingPolicy

        validated = StepHealingPolicy(
            add_missing_seams=add_missing_seams,
            reverse_inverted_shells=reverse_inverted_shells,
            orient_face_senses=orient_face_senses,
            recover_general_pcurves=recover_general_pcurves,
            stitch_gapped_topology=stitch_gapped_topology,
            collapse_micro_edges=collapse_micro_edges,
            min_edge_length=min_edge_length,
            remove_sliver_faces=remove_sliver_faces,
            normalize_periodic_seams=normalize_periodic_seams,
            orient_general_shells=orient_general_shells,
            cap_missing_faces=cap_missing_faces,
            max_healing_tolerance=max_healing_tolerance,
        )
        self.add_missing_seams = validated.add_missing_seams
        self.reverse_inverted_shells = validated.reverse_inverted_shells
        self.orient_face_senses = validated.orient_face_senses
        self.recover_general_pcurves = validated.recover_general_pcurves
        self.stitch_gapped_topology = validated.stitch_gapped_topology
        self.collapse_micro_edges = validated.collapse_micro_edges
        self.min_edge_length = validated.min_edge_length
        self.remove_sliver_faces = validated.remove_sliver_faces
        self.normalize_periodic_seams = validated.normalize_periodic_seams
        self.orient_general_shells = validated.orient_general_shells
        self.cap_missing_faces = validated.cap_missing_faces
        self.max_healing_tolerance = validated.max_healing_tolerance
        self.policy_id = canonical_fingerprint(
            {
                "kind": "brep-repair-policy",
                "healing_policy": validated.policy_id,
            }
        )

    def to_step_healing_policy(self) -> StepHealingPolicy:
        from ...interchange._step_repair import StepHealingPolicy

        return StepHealingPolicy(
            add_missing_seams=self.add_missing_seams,
            reverse_inverted_shells=self.reverse_inverted_shells,
            orient_face_senses=self.orient_face_senses,
            recover_general_pcurves=self.recover_general_pcurves,
            stitch_gapped_topology=self.stitch_gapped_topology,
            collapse_micro_edges=self.collapse_micro_edges,
            min_edge_length=self.min_edge_length,
            remove_sliver_faces=self.remove_sliver_faces,
            normalize_periodic_seams=self.normalize_periodic_seams,
            orient_general_shells=self.orient_general_shells,
            cap_missing_faces=self.cap_missing_faces,
            max_healing_tolerance=self.max_healing_tolerance,
        )


def heal_brep_model(
    model: BRepModel,
    policy: StepHealingPolicy | BRepRepairPolicy,
) -> tuple[BRepModel, BRepHealingEvidence]:
    """Run explicit displacement-bounded healing on a ``BRepModel`` with audit evidence."""
    from ...interchange._step_repair import (
        heal_brep_model_impl,
        StepHealingPolicy,
    )

    if isinstance(policy, BRepRepairPolicy):
        healing_policy = policy.to_step_healing_policy()
    elif isinstance(policy, StepHealingPolicy):
        healing_policy = policy
    else:
        raise TypeError(
            f"policy must be StepHealingPolicy or BRepRepairPolicy; got {type(policy).__name__}"
        )
    return heal_brep_model_impl(model, healing_policy)
