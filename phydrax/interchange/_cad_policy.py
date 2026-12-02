#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Shared CAD interchange policies, refusals, unit scaling, and result records."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, pi
from pathlib import Path
from typing import assert_never, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._physical import SpatialCoordinateContract
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float
from ..discretization._exact_algebraic_geometry import (
    ExactScalar,
    rational_coefficient,
)
from ..geometry.brep._boolean_core import AffinePCurve
from ..geometry.brep._constructors import BRepTessellationPolicy
from ..geometry.brep._model import BRepEntityId, BRepModel
from ..geometry.brep._patches import AbstractCurve, BSplineCurve
from ..typing import checked, parse
from ._report import (
    AdapterError,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)
from ._step_metadata import StepEntityMetadata


if TYPE_CHECKING:
    from ._cad_certification import CadImportToleranceEvidence
    from ._healing._policy import BRepHealingEvidence, BRepHealingPolicy


def assembly_use_label(owner: str | None, use_id: str, /) -> str:
    """Encode a definition-local use identity; None denotes the root table."""
    return "assembly-use:" + json.dumps(
        (owner, use_id), ensure_ascii=True, separators=(",", ":")
    )


_TWO_PI = 2.0 * pi
# Exchange formats print reals with finitely many decimal digits; an authored
# value this close (relative to its scale) to a symbolic source value is it.
_AUTHORED_DECIMAL_RELATIVE = 1.0e-12
_ZERO_UV = (Fraction(0), Fraction(0))

CadRefusalReason: TypeAlias = Literal[
    "unsupported-entity",
    "malformed",
    "dangling-reference",
    "cyclic-reference",
    "limit",
    "units",
    "inconsistent-geometry",
    "inverted-shell",
    "non-manifold",
    "inexact-export",
]


class ExactFaceGapProofUnsupportedError(ValueError):
    """Exact algebraic source face-gap replay does not cover every coedge."""


# ------------------------------------------------------------------ policies


@final
class CadCurveFitPolicy(StrictModule, NonTrainableState):
    """Error targets for continuous physical and chart-coordinate fit bounds."""

    tolerance: float = eqx.field(static=True)
    parameter_tolerance: float | None = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        tolerance: float = 1.0e-10,
        parameter_tolerance: float | None = None,
    ) -> None:
        tol = positive_finite_float(tolerance, "CadCurveFitPolicy.tolerance")
        param_tol = (
            tol
            if parameter_tolerance is None
            else positive_finite_float(
                parameter_tolerance, "CadCurveFitPolicy.parameter_tolerance"
            )
        )
        self.tolerance = tol
        self.parameter_tolerance = param_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "cad-curve-fit-policy",
                "tolerance": tol,
                "parameter_tolerance": param_tol,
            }
        )

    @property
    def resolved_parameter_tolerance(self) -> float:
        return (
            self.tolerance
            if self.parameter_tolerance is None
            else self.parameter_tolerance
        )


@final
class CadImportPolicy(StrictModule, NonTrainableState):
    """Target coordinates, physical tolerances and occurrence placement policy.

    ``maximum_placement_deviation`` is an outward point-displacement limit in
    target length units, certified per assembly occurrence using its local solid
    extent. Zero retains exact placement admission.
    """

    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    tessellation: BRepTessellationPolicy | None = eqx.field(static=True)
    pcurve_fit: CadCurveFitPolicy | None = eqx.field(static=True)
    relative_geometric_tolerance: float = eqx.field(static=True)
    maximum_placement_deviation: float = eqx.field(static=True)
    healing_policy: BRepHealingPolicy | None = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        coordinate_contract: SpatialCoordinateContract,
        tessellation: BRepTessellationPolicy | None = None,
        pcurve_fit: CadCurveFitPolicy | None = None,
        relative_geometric_tolerance: float = 1.0e-8,
        maximum_placement_deviation: float = 0.0,
        healing_policy: BRepHealingPolicy | None = None,
    ) -> None:
        if not isinstance(coordinate_contract, SpatialCoordinateContract):
            raise TypeError(
                f"CadImportPolicy.coordinate_contract must be SpatialCoordinateContract; got {type(coordinate_contract).__name__}"
            )
        if coordinate_contract.coordinate_system != "cartesian":
            raise ValueError(
                f"CadImportPolicy.coordinate_contract.coordinate_system must be cartesian; got {coordinate_contract.coordinate_system!r}"
            )
        if tessellation is not None and not isinstance(
            tessellation, BRepTessellationPolicy
        ):
            raise TypeError(
                f"CadImportPolicy.tessellation must be BRepTessellationPolicy or None; got {type(tessellation).__name__}"
            )
        if pcurve_fit is not None and not isinstance(pcurve_fit, CadCurveFitPolicy):
            raise TypeError(
                f"CadImportPolicy.pcurve_fit must be CadCurveFitPolicy or None; got {type(pcurve_fit).__name__}"
            )
        if healing_policy is not None:
            from ._healing._policy import BRepHealingPolicy as _BRepHealingPolicy

            if not isinstance(healing_policy, _BRepHealingPolicy):
                raise TypeError(
                    f"CadImportPolicy.healing_policy must be BRepHealingPolicy or None; got {type(healing_policy).__name__}"
                )
        tolerance = float(relative_geometric_tolerance)
        if (
            isinstance(relative_geometric_tolerance, (bool, np.bool_))
            or not isfinite(tolerance)
            or tolerance < 0.0
        ):
            raise ValueError(
                f"CadImportPolicy.relative_geometric_tolerance must be finite and nonnegative; got {relative_geometric_tolerance!r}"
            )
        placement_limit = float(maximum_placement_deviation)
        if (
            isinstance(maximum_placement_deviation, (bool, np.bool_))
            or not isfinite(placement_limit)
            or placement_limit < 0.0
        ):
            raise ValueError(
                "CadImportPolicy.maximum_placement_deviation must be finite and nonnegative; got an invalid limit."
            )
        self.coordinate_contract = coordinate_contract
        self.tessellation = tessellation
        self.pcurve_fit = pcurve_fit
        self.relative_geometric_tolerance = tolerance
        self.maximum_placement_deviation = placement_limit
        self.healing_policy = healing_policy
        self.policy_id = canonical_fingerprint(
            {
                "kind": "cad-import-policy",
                "spatial_id": coordinate_contract.spatial_id,
                "tessellation": (
                    None if tessellation is None else tessellation.policy_id
                ),
                "pcurve_fit": None if pcurve_fit is None else pcurve_fit.policy_id,
                "relative_geometric_tolerance": tolerance,
                **(
                    {"maximum_placement_deviation": placement_limit}
                    if placement_limit > 0.0
                    else {}
                ),
                **(
                    {"healing_policy": healing_policy.policy_id}
                    if healing_policy is not None
                    else {}
                ),
            }
        )


@final
class CadExportPolicy(StrictModule, NonTrainableState):
    """Export exact carriers or an explicitly requested certified intersection fit."""

    intersection_approximation: CadCurveFitPolicy | None = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        intersection_approximation: CadCurveFitPolicy | None = None,
    ) -> None:
        if intersection_approximation is not None and not isinstance(
            intersection_approximation, CadCurveFitPolicy
        ):
            raise TypeError(
                f"CadExportPolicy.intersection_approximation must be CadCurveFitPolicy or None; got {type(intersection_approximation).__name__}"
            )
        self.intersection_approximation = intersection_approximation
        self.policy_id = canonical_fingerprint(
            {
                "kind": "cad-export-policy",
                "intersection_approximation": (
                    None
                    if intersection_approximation is None
                    else intersection_approximation.policy_id
                ),
            }
        )


@checked
def export_loss_waivers(
    losses: Sequence[AdapterLoss],
    policy: CadExportPolicy,
    format_name: str,
    /,
) -> tuple[AdapterWaiver, ...]:
    """Bind declared format losses to the caller's explicit export policy."""
    return tuple(
        AdapterWaiver(
            loss,
            f"Explicit {format_name} export under CAD policy {policy.policy_id} "
            "accepts this declared representation change.",
        )
        for loss in losses
    )


# ------------------------------------------------------ refusals and evidence


@final
class CadRefusal(StrictModule, NonTrainableState):
    """Why one external entity was refused, with its dependency chain.

    ``chain`` lists external entity labels from the admitted root down to the
    refused ``entity`` (for example ``('#15 MANIFOLD_SOLID_BREP', ...,
    '#40 OFFSET_SURFACE')``). Labels are provenance only.
    """

    reason: CadRefusalReason = eqx.field(static=True)
    entity: str = eqx.field(static=True)
    chain: tuple[str, ...] = eqx.field(static=True)
    message: str = eqx.field(static=True)

    def __init__(
        self,
        reason: CadRefusalReason,
        entity: str,
        chain: Sequence[str],
        message: str,
    ) -> None:
        parsed_reason = parse(reason, CadRefusalReason, "CadRefusal.reason")
        if not isinstance(message, str) or not message:
            raise ValueError(
                f"CadRefusal.message must be a nonempty string; got {message!r}"
            )
        self.reason = parsed_reason
        self.entity = entity
        self.chain = tuple(str(item) for item in chain)
        self.message = message


def _refusal_status(reason: CadRefusalReason, /) -> AdapterStatus:
    match reason:
        case "unsupported-entity" | "inexact-export":
            return AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        case "malformed" | "dangling-reference" | "cyclic-reference" | "limit":
            return AdapterStatus.MALFORMED_SOURCE
        case "units" | "inconsistent-geometry" | "non-manifold" | "inverted-shell":
            return AdapterStatus.INCONSISTENT_SOURCE
        case _:
            assert_never(reason)


class CadCodecInvariantError(RuntimeError):
    """Indicate an inconsistent prepared CAD codec state."""


class CadInterchangeError(AdapterError):
    """Fail-closed CAD import/export refusal carrying its dependency chain."""

    refusal: CadRefusal

    def __init__(self, refusal: CadRefusal, /) -> None:
        self.refusal = refusal
        chain = " -> ".join(refusal.chain)
        detail = f"{refusal.message} [{refusal.entity}]"
        super().__init__(
            _refusal_status(refusal.reason),
            detail if not chain else f"{detail} via {chain}",
        )


def refuse(
    reason: CadRefusalReason, entity: str, message: str, /, chain: Sequence[str] = ()
) -> CadInterchangeError:
    """Build the typed refusal for one external entity (raised by the caller)."""
    return CadInterchangeError(CadRefusal(reason, entity, tuple(chain), message))


def _rational_affine_pcurve(
    curve: AbstractCurve,
    matrix: Sequence[Sequence[ExactScalar]],
    offset: Sequence[ExactScalar],
    label: str,
    /,
) -> AffinePCurve:
    try:
        exact_matrix = tuple(
            tuple(rational_coefficient(value, role=label) for value in row)
            for row in matrix
        )
        exact_offset = tuple(rational_coefficient(value, role=label) for value in offset)
    except ValueError as error:
        raise refuse(
            "unsupported-entity",
            label,
            "A native p-curve affine map requires exact rational coefficients.",
        ) from error
    return AffinePCurve(
        curve,
        np.asarray(exact_matrix, dtype=object),
        np.asarray(exact_offset, dtype=object),
    )


@final
class CadCoverage(StrictModule, NonTrainableState):
    """Admitted entity counts and the p-curve origin of every model coedge.

    ``pcurves_from_file + pcurves_recovered + pcurves_absent`` is the number of
    model coedges; see `PCurveOrigin` for the categories.
    """

    entity_counts: tuple[tuple[str, int], ...] = eqx.field(static=True)
    pcurves_from_file: int = eqx.field(static=True)
    pcurves_recovered: int = eqx.field(static=True)
    pcurves_absent: int = eqx.field(static=True)
    degenerate_edges: int = eqx.field(static=True)
    natural_boundaries: int = eqx.field(static=True)

    def __init__(
        self,
        entity_counts: tuple[tuple[str, int], ...],
        pcurves_from_file: int,
        pcurves_recovered: int,
        pcurves_absent: int,
        degenerate_edges: int,
        natural_boundaries: int,
    ) -> None:
        if not isinstance(entity_counts, tuple) or any(
            not isinstance(pair, tuple) or len(pair) != 2 for pair in entity_counts
        ):
            raise ValueError(
                f"CadCoverage.entity_counts must contain immutable name/count pairs; got {entity_counts!r}"
            )
        names: set[str] = set()
        for name, count in entity_counts:
            if not isinstance(name, str) or not name or name in names:
                raise ValueError(
                    f"CadCoverage.entity_counts must have unique nonempty entity names; got {name!r}"
                )
            names.add(name)
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, int)
                or count < 0
            ):
                raise ValueError(
                    f"CadCoverage.entity_counts must contain nonnegative integer counts; got {count!r}"
                )
        for name, value in (
            ("pcurves_from_file", pcurves_from_file),
            ("pcurves_recovered", pcurves_recovered),
            ("pcurves_absent", pcurves_absent),
            ("degenerate_edges", degenerate_edges),
            ("natural_boundaries", natural_boundaries),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"CadCoverage.{name} must be a nonnegative integer; got {value!r}"
                )
        self.entity_counts = entity_counts
        self.pcurves_from_file = pcurves_from_file
        self.pcurves_recovered = pcurves_recovered
        self.pcurves_absent = pcurves_absent
        self.degenerate_edges = degenerate_edges
        self.natural_boundaries = natural_boundaries


@dataclass(frozen=True, slots=True)
class _ChartClosureRepair:
    """One clamped p-curve end pole moved onto its predecessor's chart end."""

    coedge: int
    label: str
    pole: int
    previous: tuple[Fraction, ...]
    moved: tuple[Fraction, ...]

    @property
    def displacement(self) -> Fraction:
        """The exact max-norm chart distance the pole moved."""
        return max(
            abs(moved - previous)
            for moved, previous in zip(self.moved, self.previous, strict=True)
        )

    def loss(self, gap_bound: float, tolerance: float, /) -> AdapterLoss:
        """Declare the repair with the face-gap proof that admitted it."""
        previous = ", ".join(float(value).hex() for value in self.previous)
        moved = ", ".join(float(value).hex() for value in self.moved)
        return AdapterLoss(
            f"geometry.chart-closure:{self.label}",
            "import",
            "transformed",
            f"coedge={self.coedge}, pole={self.pole}, previous=({previous}), "
            f"moved=({moved}), chart-displacement={float(self.displacement):.17g}, "
            f"certified-face-gap={gap_bound:.17g}, import-tolerance={tolerance:.17g}; "
            "a clamped p-curve end pole was moved onto its predecessor's exact "
            "chart end so the trim loop closes, and the edge's face gap was "
            "re-certified against the import tolerance.",
            changes_interpretation=False,
        )


def _clamped_pole_moved_to(
    curve: AbstractCurve,
    parameter: float,
    target: tuple[ExactScalar, ...],
    /,
) -> tuple[BSplineCurve, int, tuple[Fraction, ...], tuple[Fraction, ...]] | None:
    """The clamped B-spline with its end pole at ``parameter`` moved onto ``target``."""
    if not isinstance(curve, BSplineCurve) or len(target) != curve.ambient_dimension:
        return None
    knots = curve.exact_knots
    controls = curve.exact_control_points
    degree, count = curve.degree, len(controls)
    exact = Fraction.from_float(parameter)
    if all(knot == exact for knot in knots[: degree + 1]):
        index = 0
    elif all(knot == exact for knot in knots[count:]):
        index = count - 1
    else:
        return None
    pole = tuple(value for value in target if isinstance(value, Fraction))
    previous = tuple(value for value in controls[index] if isinstance(value, Fraction))
    if (
        len(pole) != len(target)
        or len(previous) != len(target)
        or any(Fraction(float(value)) != value for value in pole)
        or pole == previous
    ):
        return None
    exact_controls = (*controls[:index], pole, *controls[index + 1 :])
    numeric = np.array(curve.control_points, dtype=np.float64)
    numeric[index] = [float(value) for value in pole]
    closed = BSplineCurve(
        numeric,
        curve.weights,
        curve.knots,
        degree,
        exact_control_points=exact_controls,
        exact_weights=curve.exact_weights,
        exact_knots=knots,
    )
    return closed, index, previous, pole


def _tolerance_envelope(
    certified: float | None,
    declared: float | None,
) -> float | None:
    """Return the available bound maximum; None denotes absent evidence."""
    if certified is None:
        return declared
    if declared is None:
        return certified
    return max(certified, declared)


@final
class _CadDeclaredTolerances(StrictModule, NonTrainableState):
    source_bounds: tuple[float | None, ...] = eqx.field(static=True)
    source_tolerance: float | None = eqx.field(static=True)
    losses: tuple[AdapterLoss, ...] = eqx.field(static=True)


def _prepare_declared_tolerances(
    entities: tuple[BRepEntityId, ...],
    declared: Sequence[tuple[BRepEntityId | None, float]],
    limit: float,
) -> _CadDeclaredTolerances:
    represented = set(entities)
    source: dict[BRepEntityId, float] = {}
    global_source: float | None = None
    failed: dict[str, list[str]] = {}
    for entity, value in declared:
        value = finite_real_scalar(value, "build_cad_import_tolerance_evidence.declared")
        if value < 0.0:
            raise ValueError(
                f"build_cad_import_tolerance_evidence.declared must contain nonnegative tolerances; got {value!r}"
            )
        carried = entity is None or entity in represented
        if entity is None:
            global_source = value if global_source is None else max(global_source, value)
        elif carried:
            source[entity] = max(source.get(entity, value), value)
        if not carried or value > limit:
            kind = "global" if entity is None else entity.kind
            label = (
                "global"
                if entity is None
                else f"{entity.kind}:{entity.index}@{entity.source_revision}/{entity.occurrence_path!r}"
            )
            reason = "unrepresented-entity" if not carried else "declared-limit-exceeded"
            failed.setdefault(kind, []).append(
                f"entity={label}, declared={value:.17g}, limit={limit:.17g}, reason={reason}"
            )
    return _CadDeclaredTolerances(
        source_bounds=tuple(
            _tolerance_envelope(source.get(entity), global_source) for entity in entities
        ),
        source_tolerance=global_source,
        losses=tuple(
            AdapterLoss(
                f"source-tolerance:{kind}",
                "import",
                "transformed",
                "Source tolerance exceeds the imported model declared limit or cannot be carried; "
                + "; ".join(sorted(details)),
                changes_interpretation=False,
            )
            for kind, details in sorted(failed.items())
        ),
    )


def unrepresentable_cad_tolerance_loss(
    entity: str, declared: float, source_unit: str, limit: float, /
) -> AdapterLoss:
    """Record a valid source declaration whose converted bound is unavailable."""
    return AdapterLoss(
        f"source-tolerance:unrepresentable:{entity}",
        "import",
        "dropped",
        f"entity={entity}, declared={declared:.17g}, source-unit={source_unit}, "
        f"limit={limit:.17g}, reason=unrepresentable-target-bound",
        changes_interpretation=False,
    )


def _canonical_source_tolerances(
    declarations: tuple[tuple[str, float], ...],
) -> tuple[tuple[str, float], ...]:
    """Normalize raw source-length declarations by their external field references."""
    if not isinstance(declarations, tuple):
        raise TypeError(
            f"CadImportResult.source_tolerances must be an immutable tuple; got {type(declarations).__name__}"
        )
    rows: list[tuple[str, float]] = []
    references: set[str] = set()
    for declaration in declarations:
        if not isinstance(declaration, tuple) or len(declaration) != 2:
            raise ValueError(
                f"CadImportResult.source_tolerances must contain reference/value pairs; got {declaration!r}"
            )
        reference, value = declaration
        if not isinstance(reference, str):
            raise TypeError(
                f"CadImportResult.source_tolerances.reference must be a string; got {type(reference).__name__}"
            )
        if not reference or not reference.strip() or reference in references:
            raise ValueError(
                f"CadImportResult.source_tolerances.reference must be nonempty and unique; got {reference!r}"
            )
        references.add(reference)
        tolerance = finite_real_scalar(
            value, f"CadImportResult.source_tolerances.{reference}"
        )
        if tolerance < 0.0:
            raise ValueError(
                f"CadImportResult.source_tolerances.{reference} must be nonnegative; got {tolerance!r}"
            )
        rows.append((reference, tolerance))
    return tuple(sorted(rows))


@final
class CadImportResult(StrictModule):
    """Return native B-Rep geometry and evidence; source-path provenance is nonidentity."""

    model: BRepModel
    format: str = eqx.field(static=True)
    schema: str = eqx.field(static=True)
    source_digest: str = eqx.field(static=True)
    source_length_unit_meters: float = eqx.field(static=True)
    source_angle_unit_radians: float = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    coverage: CadCoverage = eqx.field(static=True)
    provenance: tuple[tuple[str, str], ...] = eqx.field(static=True)
    entity_metadata: StepEntityMetadata | None = eqx.field(static=True)
    result_id: str = eqx.field(static=True)
    source_tolerance: float | None = eqx.field(static=True)
    source_tolerances: tuple[tuple[str, float], ...] = eqx.field(static=True)
    tolerance_evidence: CadImportToleranceEvidence | None = eqx.field(static=True)
    healing_evidence: BRepHealingEvidence | None = eqx.field(static=True)
    representation_units: tuple[tuple[str, float, float], ...] = eqx.field(static=True)

    def __init__(
        self,
        model: BRepModel,
        format: str,
        schema: str,
        source_digest: str,
        source_length_unit_meters: float,
        source_angle_unit_radians: float,
        report: AdapterReport,
        coverage: CadCoverage,
        provenance: tuple[tuple[str, str], ...],
        entity_metadata: StepEntityMetadata | None,
        source_tolerance: float | None = None,
        source_tolerances: tuple[tuple[str, float], ...] = (),
        tolerance_evidence: CadImportToleranceEvidence | None = None,
        healing_evidence: BRepHealingEvidence | None = None,
        representation_units: tuple[tuple[str, float, float], ...] = (),
    ) -> None:
        if not isinstance(model, BRepModel):
            raise TypeError(
                f"CadImportResult.model must be BRepModel; got {type(model).__name__}"
            )
        if (
            not isinstance(source_digest, str)
            or len(source_digest) != 64
            or source_digest != source_digest.lower()
            or any(character not in "0123456789abcdef" for character in source_digest)
        ):
            raise ValueError(
                "CadImportResult.source_digest must be a lowercase SHA-256 digest."
            )
        if not isinstance(report, AdapterReport) or not report.valid:
            raise ValueError(
                f"CadImportResult.report must be a valid AdapterReport; got type={type(report).__name__}, valid={report.valid if isinstance(report, AdapterReport) else 'not-AdapterReport'}"
            )
        if not isinstance(coverage, CadCoverage):
            raise TypeError(
                f"CadImportResult.coverage must be CadCoverage; got {type(coverage).__name__}"
            )
        if entity_metadata is not None and not isinstance(
            entity_metadata, StepEntityMetadata
        ):
            raise TypeError(
                f"CadImportResult.entity_metadata must be StepEntityMetadata or None; got {type(entity_metadata).__name__}"
            )
        if entity_metadata is not None and (
            format != "step" or entity_metadata.model_id != model.model_id
        ):
            raise ValueError(
                f"CadImportResult.entity_metadata must belong to the imported STEP model; got format={format!r}, metadata_model={entity_metadata.model_id!r}, model={model.model_id!r}"
            )
        resolved_source_tolerance: float | None = None
        if source_tolerance is not None:
            resolved_source_tolerance = finite_real_scalar(
                source_tolerance, "CadImportResult.source_tolerance"
            )
            if resolved_source_tolerance < 0.0:
                raise ValueError(
                    f"CadImportResult.source_tolerance must be nonnegative; got {resolved_source_tolerance!r}"
                )
        canonical_tolerances = _canonical_source_tolerances(source_tolerances)
        _validate_cad_import_proofs(model, tolerance_evidence, healing_evidence)
        mixed_lengths, mixed_angles = _validate_cad_representation_units(
            representation_units, source_length_unit_meters, source_angle_unit_radians
        )
        self.model = model
        self.format = format
        self.schema = schema
        self.source_digest = source_digest
        self.source_length_unit_meters = source_length_unit_meters
        self.source_angle_unit_radians = source_angle_unit_radians
        self.report = report
        self.coverage = coverage
        self.provenance = provenance
        self.entity_metadata = entity_metadata
        self.source_tolerance = resolved_source_tolerance
        self.source_tolerances = canonical_tolerances
        self.tolerance_evidence = tolerance_evidence
        self.healing_evidence = healing_evidence
        self.representation_units = representation_units
        self.result_id = canonical_fingerprint(
            {
                "kind": "cad-import-result",
                "model": model.model_id,
                "format": format,
                "schema": schema,
                "source_digest": source_digest,
                "units": [
                    self.common_source_length_unit_meters,
                    self.common_source_angle_unit_radians,
                ],
                **(
                    {
                        "representation_units": [
                            [label, length, angle]
                            for label, length, angle in representation_units
                        ]
                    }
                    if mixed_lengths or mixed_angles
                    else {}
                ),
                "source_tolerance": resolved_source_tolerance,
                "source_tolerances": [list(row) for row in canonical_tolerances],
                "tolerance_evidence": (
                    None if tolerance_evidence is None else tolerance_evidence.evidence_id
                ),
                "report": report.report_id,
                "coverage": {
                    "entity_counts": [list(pair) for pair in coverage.entity_counts],
                    "pcurves_from_file": coverage.pcurves_from_file,
                    "pcurves_recovered": coverage.pcurves_recovered,
                    "pcurves_absent": coverage.pcurves_absent,
                    "degenerate_edges": coverage.degenerate_edges,
                    "natural_boundaries": coverage.natural_boundaries,
                },
                "provenance": [
                    list(pair) for pair in provenance if pair[0] != "source-path"
                ],
                **(
                    {}
                    if entity_metadata is None
                    else {"entity_metadata": entity_metadata.metadata_id}
                ),
                **(
                    {}
                    if healing_evidence is None
                    else {"healing_evidence": healing_evidence.evidence_id}
                ),
            }
        )

    @property
    def common_source_length_unit_meters(self) -> float | None:
        """Return the single common source length unit in meters, or None when mixed."""
        if self.representation_units:
            unique = {row[1] for row in self.representation_units}
            if len(unique) > 1:
                return None
        return (
            None
            if not isfinite(self.source_length_unit_meters)
            else self.source_length_unit_meters
        )

    @property
    def common_source_angle_unit_radians(self) -> float | None:
        """Return the single common source angle unit in radians, or None when mixed."""
        if self.representation_units:
            unique = {row[2] for row in self.representation_units}
            if len(unique) > 1:
                return None
        return (
            None
            if not isfinite(self.source_angle_unit_radians)
            else self.source_angle_unit_radians
        )


@final
class CadExportResult(StrictModule, NonTrainableState):
    """Published CAD path, entity inventory, provenance and codec evidence."""

    path: Path = eqx.field(static=True)
    format: str = eqx.field(static=True)
    schema: str = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    entity_counts: tuple[tuple[str, int], ...] = eqx.field(static=True)
    provenance: tuple[tuple[str, str], ...] = eqx.field(static=True)

    def __init__(
        self,
        path: Path,
        format: str,
        schema: str,
        report: AdapterReport,
        entity_counts: tuple[tuple[str, int], ...],
        provenance: tuple[tuple[str, str], ...] = (),
    ) -> None:
        if not isinstance(path, Path):
            raise TypeError("CadExportResult.path must be a pathlib.Path.")
        if not isinstance(report, AdapterReport) or not report.valid:
            raise ValueError(
                "CadExportResult.report must be a valid AdapterReport; got invalid report"
            )
        if not isinstance(entity_counts, tuple) or any(
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not pair[0]
            or isinstance(pair[1], bool)
            or not isinstance(pair[1], int)
            or pair[1] < 0
            for pair in entity_counts
        ):
            raise ValueError(
                "CadExportResult.entity_counts must contain named nonnegative counts."
            )
        if not isinstance(provenance, tuple) or any(
            not isinstance(pair, tuple)
            or len(pair) != 2
            or any(not isinstance(value, str) or not value for value in pair)
            for pair in provenance
        ):
            raise ValueError(
                f"CadExportResult.provenance must contain nonempty source-key/external-reference pairs; got {provenance!r}"
            )
        self.path = path
        self.format = format
        self.schema = schema
        self.report = report
        self.entity_counts = entity_counts
        self.provenance = provenance


@checked
def build_cad_export_report(
    model: BRepModel,
    target_digest: str,
    policy: CadExportPolicy,
    /,
    *,
    format_name: str,
    qualifiers: Mapping[str, str],
    preserved_fields: Sequence[str],
    coordinate_mapping: Sequence[str] = (),
    assumptions: Sequence[str] = (),
    target_id: str | None = None,
    stage: str = "host-export",
    source_profile: AdapterFormatProfile | None = None,
    extra_losses: Sequence[AdapterLoss] = (),
    waiver_format_name: str | None = None,
) -> AdapterReport:
    """Build format and physical-loss evidence for an exported native model."""
    losses = tuple(extra_losses)
    return AdapterReport(
        AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS,
        "phydrax-brep",
        format_name,
        source_id=model.model_id,
        target_id=target_digest if target_id is None else target_id,
        stage=stage,
        source_profile=source_profile,
        target_profile=AdapterFormatProfile(
            format_name,
            qualifiers=dict(qualifiers),
        ),
        preserved_fields=tuple(preserved_fields),
        coordinate_mapping=tuple(coordinate_mapping),
        assumptions=tuple(assumptions),
        losses=losses,
        waivers=export_loss_waivers(
            losses,
            policy,
            format_name.upper() if waiver_format_name is None else waiver_format_name,
        ),
    )


@final
class CadExportTolerances(StrictModule, NonTrainableState):
    """Certified physical-length bounds rounded upward for 17-digit output."""

    vertex_bounds: tuple[float, ...] = eqx.field(static=True)
    edge_bounds: tuple[float, ...] = eqx.field(static=True)
    face_bounds: tuple[float, ...] = eqx.field(static=True)
    uncertainty: float = eqx.field(static=True)


def _written_upper_bound(value: float) -> float:
    if not isfinite(value) or value < 0.0:
        raise refuse(
            "inexact-export",
            "tolerance",
            f"CadExportTolerances.uncertainty must have a finite nonnegative certified bound; got {value!r}",
        )
    # Decimal output must not round below the binary certified endpoint.
    endpoint = Fraction(value)
    while Fraction(format(value, ".17g")) < endpoint:
        if value == np.finfo(np.float64).max:
            raise refuse(
                "inexact-export",
                "tolerance",
                f"CadExportTolerances.uncertainty must have finite upward 17-digit output; got {value!r}",
            )
        value = float(np.nextafter(value, np.inf))
    return value


# --------------------------------------------------------------------- units


_SI_PREFIX_EXPONENTS: dict[str, int] = {
    "EXA": 18,
    "PETA": 15,
    "TERA": 12,
    "GIGA": 9,
    "MEGA": 6,
    "KILO": 3,
    "HECTO": 2,
    "DECA": 1,
    "DECI": -1,
    "CENTI": -2,
    "MILLI": -3,
    "MICRO": -6,
    "NANO": -9,
    "PICO": -12,
    "FEMTO": -15,
    "ATTO": -18,
}


def si_prefix_scale(prefix: str | None, /) -> Fraction:
    """Return the rational SI prefix factor (``None`` is the unprefixed unit)."""
    if prefix is None:
        return Fraction(1)
    if prefix not in _SI_PREFIX_EXPONENTS:
        raise ValueError(
            f"SIPrefix.prefix must be a supported prefix name; got {prefix!r}"
        )
    return Fraction(10) ** _SI_PREFIX_EXPONENTS[prefix]


def si_prefix_for(scale: Fraction, /) -> str | None:
    """The SI prefix whose factor is exactly ``scale`` (``""`` for one), else None."""
    if scale == 1:
        return ""
    for prefix, exponent in _SI_PREFIX_EXPONENTS.items():
        if Fraction(10) ** exponent == scale:
            return prefix
    return None


@checked
def length_factor(
    source_meters: Fraction, contract: SpatialCoordinateContract, /
) -> float:
    """Return the source-to-target length factor from a rational unit ratio."""
    return float(source_meters / contract.length_unit.scale_to_reference)


def _validate_cad_import_proofs(
    model: BRepModel,
    tolerance_evidence: CadImportToleranceEvidence | None,
    healing_evidence: BRepHealingEvidence | None,
) -> None:
    if tolerance_evidence is not None:
        from ._cad_certification import (
            CadImportToleranceEvidence as _CadImportToleranceEvidence,
        )

        if not isinstance(tolerance_evidence, _CadImportToleranceEvidence):
            raise TypeError(
                f"CadImportResult.tolerance_evidence must be CadImportToleranceEvidence or None; got {type(tolerance_evidence).__name__}"
            )
        if tolerance_evidence.model_id != model.model_id:
            raise ValueError(
                f"CadImportResult.tolerance_evidence.model_id must match the imported model; got {tolerance_evidence.model_id!r}, expected={model.model_id!r}"
            )
    if healing_evidence is not None:
        from ._healing._policy import BRepHealingEvidence as _BRepHealingEvidence

        if not isinstance(healing_evidence, _BRepHealingEvidence):
            raise TypeError(
                f"CadImportResult.healing_evidence must be BRepHealingEvidence or None; got {type(healing_evidence).__name__}"
            )


def _validate_cad_representation_units(
    representation_units: tuple[tuple[str, float, float], ...],
    source_length_unit_meters: float,
    source_angle_unit_radians: float,
) -> tuple[bool, bool]:
    for rep_label, rep_length, rep_angle in representation_units:
        if not isinstance(rep_label, str) or not rep_label:
            raise ValueError(
                "CadImportResult.representation_units labels must be nonempty strings."
            )
        positive_finite_float(
            rep_length, f"CadImportResult.representation_units[{rep_label}].length"
        )
        positive_finite_float(
            rep_angle, f"CadImportResult.representation_units[{rep_label}].angle"
        )
    mixed_lengths = len({row[1] for row in representation_units}) > 1
    mixed_angles = len({row[2] for row in representation_units}) > 1
    if not (mixed_lengths and np.isnan(source_length_unit_meters)):
        positive_finite_float(
            source_length_unit_meters,
            "CadImportResult.source_length_unit_meters",
        )
    if not (mixed_angles and np.isnan(source_angle_unit_radians)):
        positive_finite_float(
            source_angle_unit_radians,
            "CadImportResult.source_angle_unit_radians",
        )
    return mixed_lengths, mixed_angles
