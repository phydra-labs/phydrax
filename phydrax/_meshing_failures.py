#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Layer-0 meshing failure records and categories."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from ._fingerprint import canonical_fingerprint
from ._validation import finite_real_scalar, normalized_identifier


@dataclass(frozen=True, slots=True)
class MeshingFailureEvidence:
    """Requested and achieved values retained with one failed meshing operation."""

    requested_quantities: tuple[tuple[str, float], ...]
    achieved_quantities: tuple[tuple[str, float], ...]
    checkpoint: str
    logical_findings: tuple[str, ...]
    evidence_id: str = field(init=False)

    def __init__(
        self,
        *,
        requested_quantities: Mapping[str, float] | Sequence[tuple[str, float]] = (),
        achieved_quantities: Mapping[str, float] | Sequence[tuple[str, float]] = (),
        checkpoint: str = "",
        logical_findings: Sequence[str] = (),
    ) -> None:
        def quantities(
            values: Mapping[str, float] | Sequence[tuple[str, float]],
            name: str,
        ) -> tuple[tuple[str, float], ...]:
            entries = values.items() if isinstance(values, Mapping) else values
            records: list[tuple[str, float]] = []
            names: set[str] = set()
            for entry in entries:
                if not isinstance(entry, tuple) or len(entry) != 2:
                    raise ValueError(
                        f"MeshingFailureEvidence.{name} must contain name/value pairs."
                    )
                key = normalized_identifier(entry[0], f"{name}.name")
                if key in names:
                    raise ValueError(
                        f"MeshingFailureEvidence.{name} quantity names must be unique."
                    )
                names.add(key)
                value = finite_real_scalar(entry[1], f"{name}.{key}")
                records.append((key, value))
            return tuple(sorted(records))

        if not isinstance(checkpoint, str):
            raise TypeError("MeshingFailureEvidence.checkpoint must be a string.")
        if not isinstance(logical_findings, Sequence) or isinstance(
            logical_findings, (str, bytes)
        ):
            raise TypeError(
                "MeshingFailureEvidence.logical_findings must be a sequence of strings."
            )
        findings = tuple(
            normalized_identifier(value, "logical finding") for value in logical_findings
        )
        requested = quantities(requested_quantities, "requested_quantities")
        achieved = quantities(achieved_quantities, "achieved_quantities")
        checkpoint_ = checkpoint.strip()
        object.__setattr__(self, "requested_quantities", requested)
        object.__setattr__(self, "achieved_quantities", achieved)
        object.__setattr__(self, "checkpoint", checkpoint_)
        object.__setattr__(self, "logical_findings", findings)
        object.__setattr__(
            self,
            "evidence_id",
            canonical_fingerprint(
                {
                    "kind": "meshing-failure-evidence",
                    "requested_quantities": requested,
                    "achieved_quantities": achieved,
                    "checkpoint": checkpoint_,
                    "logical_findings": findings,
                }
            ),
        )


class MeshingFailureCategory(StrEnum):
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    INVALID_SPECIFICATION = "invalid_specification"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNSUPPORTED_COMBINATION = "unsupported_combination"
    INVALID_SOURCE = "invalid_source"
    SCOPE_RESOLUTION_FAILED = "scope_resolution_failed"
    CONTROL_CONFLICT = "control_conflict"
    REGION_RESOLUTION_FAILED = "region_resolution_failed"
    PROVIDER_EXECUTION_FAILED = "provider_execution_failed"
    INTERRUPTED = "interrupted"
    TIMED_OUT = "timed_out"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    CONVERSION_FAILED = "conversion_failed"
    CANONICALIZATION_FAILED = "canonicalization_failed"
    ASSOCIATION_FAILED = "association_failed"
    AUDIT_FAILED = "audit_failed"
    QUALITY_REJECTED = "quality_rejected"
    COMPLIANCE_FAILED = "compliance_failed"
    LINEAGE_FAILED = "lineage_failed"
    TRANSFER_FAILED = "transfer_failed"


class MeshingFailure(RuntimeError):
    def __init__(
        self,
        category: MeshingFailureCategory,
        message: str,
        /,
        *,
        provider_code: str = "",
        stage: str = "",
        entity_ids: tuple[int, ...] = (),
        locations: tuple[tuple[float, ...], ...] = (),
        evidence: MeshingFailureEvidence | None = None,
    ) -> None:
        if not isinstance(category, MeshingFailureCategory):
            raise TypeError("category must be MeshingFailureCategory.")
        text = str(message).strip()
        if not text:
            raise ValueError("Meshing failures require a message.")
        if evidence is not None and not isinstance(evidence, MeshingFailureEvidence):
            raise TypeError("evidence must be MeshingFailureEvidence or None.")
        self.category = category
        self.provider_code = str(provider_code)
        self.stage = str(stage)
        self.entity_ids = tuple(entity_ids)
        self.locations = tuple(
            tuple(float(component) for component in point) for point in locations
        )
        self.evidence = MeshingFailureEvidence() if evidence is None else evidence
        self.evidence_id = self.evidence.evidence_id
        super().__init__(text)


__all__ = [
    "MeshingFailure",
    "MeshingFailureCategory",
    "MeshingFailureEvidence",
]
