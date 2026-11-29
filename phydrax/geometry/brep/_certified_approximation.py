#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified-bounded approximation policy and evidence contracts."""

from __future__ import annotations

import math
from typing import final, Literal, TypeAlias

import equinox as eqx

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked, parse


CertifiedApproximationMode: TypeAlias = Literal["exact_only", "certified_bounded"]
CertifiedApproximationContinuity: TypeAlias = Literal["G0", "G1", "G2"]
CertifiedApproximationStatus: TypeAlias = Literal["certified", "refused", "unresolved"]


def _positive_finite_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}.")
    return scalar


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative; got {value!r}.")
    return scalar


@final
class CertifiedApproximationPolicy(StrictModule, NonTrainableState):
    """Explicit opt-in policy for certified-bounded non-rational CAD constructions.

    Default Phydrax CAD APIs remain fail-closed exact. Passing an explicit
    ``CertifiedApproximationPolicy`` authorizes bounded spline/envelope
    construction with continuous whole-domain position, continuity, and
    regularity proofs.
    """

    mode: CertifiedApproximationMode = eqx.field(static=True)
    position_tolerance: float = eqx.field(static=True)
    angular_tolerance: float = eqx.field(static=True)
    curvature_tolerance: float | None = eqx.field(static=True)
    required_continuity: CertifiedApproximationContinuity = eqx.field(static=True)
    max_degree: int = eqx.field(static=True)
    max_spans: int = eqx.field(static=True)
    require_regularity_proof: bool = eqx.field(static=True)
    require_non_self_intersection_proof: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        mode: CertifiedApproximationMode = "certified_bounded",
        position_tolerance: float = 1e-6,
        angular_tolerance: float = 1e-4,
        curvature_tolerance: float | None = None,
        required_continuity: CertifiedApproximationContinuity = "G1",
        max_degree: int = 5,
        max_spans: int = 64,
        require_regularity_proof: bool = True,
        require_non_self_intersection_proof: bool = False,
    ) -> None:
        parsed_mode = parse(mode, CertifiedApproximationMode, "approximation.mode")
        parsed_continuity = parse(
            required_continuity,
            CertifiedApproximationContinuity,
            "approximation.required_continuity",
        )
        pos_tol = _positive_finite_float(
            position_tolerance, "approximation.position_tolerance"
        )
        ang_tol = _positive_finite_float(
            angular_tolerance, "approximation.angular_tolerance"
        )
        if ang_tol >= math.pi:
            raise ValueError(
                f"approximation.angular_tolerance must be less than pi; got {angular_tolerance!r}."
            )
        curv_tol = (
            None
            if curvature_tolerance is None
            else _positive_finite_float(
                curvature_tolerance, "approximation.curvature_tolerance"
            )
        )
        if isinstance(max_degree, bool) or not isinstance(max_degree, int):
            raise TypeError("approximation.max_degree must be an integer.")
        if max_degree < 1 or max_degree > 9:
            raise ValueError(
                f"approximation.max_degree must be in [1, 9]; got {max_degree}."
            )
        if isinstance(max_spans, bool) or not isinstance(max_spans, int):
            raise TypeError("approximation.max_spans must be an integer.")
        if max_spans < 1 or max_spans > 4096:
            raise ValueError(
                f"approximation.max_spans must be in [1, 4096]; got {max_spans}."
            )
        if not isinstance(require_regularity_proof, bool):
            raise TypeError("approximation.require_regularity_proof must be a boolean.")
        if not isinstance(require_non_self_intersection_proof, bool):
            raise TypeError(
                "approximation.require_non_self_intersection_proof must be a boolean."
            )
        self.mode = parsed_mode
        self.position_tolerance = pos_tol
        self.angular_tolerance = ang_tol
        self.curvature_tolerance = curv_tol
        self.required_continuity = parsed_continuity
        self.max_degree = max_degree
        self.max_spans = max_spans
        self.require_regularity_proof = require_regularity_proof
        self.require_non_self_intersection_proof = require_non_self_intersection_proof
        self.policy_id = canonical_fingerprint(
            {
                "kind": "certified-approximation-policy",
                "mode": parsed_mode,
                "position_tolerance": pos_tol,
                "angular_tolerance": ang_tol,
                "curvature_tolerance": curv_tol,
                "required_continuity": parsed_continuity,
                "max_degree": max_degree,
                "max_spans": max_spans,
                "require_regularity_proof": require_regularity_proof,
                "require_non_self_intersection_proof": require_non_self_intersection_proof,
            }
        )


@final
class CertifiedApproximationEvidence(StrictModule, NonTrainableState):
    """Continuous whole-domain certification bounds for a certified bounded-approximation CAD artifact."""

    status: CertifiedApproximationStatus = eqx.field(static=True)
    operation: str = eqx.field(static=True)
    source_revisions: tuple[str, ...] = eqx.field(static=True)
    target_revision: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)
    position_bound: float = eqx.field(static=True)
    angular_bound: float = eqx.field(static=True)
    curvature_bound: float | None = eqx.field(static=True)
    minimum_jacobian_lower_bound: float = eqx.field(static=True)
    regularity_certified: bool = eqx.field(static=True)
    non_self_intersection_certified: bool = eqx.field(static=True)
    differentiable_fixed_topology: bool = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: CertifiedApproximationStatus,
        operation: str,
        source_revisions: tuple[str, ...],
        target_revision: str,
        policy_id: str,
        position_bound: float,
        angular_bound: float,
        curvature_bound: float | None = None,
        minimum_jacobian_lower_bound: float = 0.0,
        regularity_certified: bool = False,
        non_self_intersection_certified: bool = False,
        differentiable_fixed_topology: bool = False,
        reason: str = "",
    ) -> None:
        parsed_status = parse(
            status, CertifiedApproximationStatus, "approximation_evidence.status"
        )
        if not isinstance(operation, str) or not operation:
            raise ValueError("approximation_evidence.operation must be non-empty.")
        if not isinstance(source_revisions, tuple) or not all(
            isinstance(item, str) for item in source_revisions
        ):
            raise TypeError(
                "approximation_evidence.source_revisions must be a tuple of strings."
            )
        if not isinstance(target_revision, str):
            raise TypeError("approximation_evidence.target_revision must be a string.")
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("approximation_evidence.policy_id must be non-empty.")
        if not isinstance(reason, str):
            raise TypeError("approximation_evidence.reason must be a string.")
        for flag_name, flag_val in (
            ("regularity_certified", regularity_certified),
            ("non_self_intersection_certified", non_self_intersection_certified),
            ("differentiable_fixed_topology", differentiable_fixed_topology),
        ):
            if not isinstance(flag_val, bool):
                raise TypeError(f"approximation_evidence.{flag_name} must be a boolean.")
        pos_b = _nonnegative_finite_float(
            position_bound, "approximation_evidence.position_bound"
        )
        ang_b = _nonnegative_finite_float(
            angular_bound, "approximation_evidence.angular_bound"
        )
        curv_b = (
            None
            if curvature_bound is None
            else _nonnegative_finite_float(
                curvature_bound, "approximation_evidence.curvature_bound"
            )
        )
        jac_b = _nonnegative_finite_float(
            minimum_jacobian_lower_bound,
            "approximation_evidence.minimum_jacobian_lower_bound",
        )
        if parsed_status == "certified" and regularity_certified and not (jac_b > 0.0):
            raise ValueError(
                "Certified regular approximation requires positive minimum_jacobian_lower_bound."
            )
        self.status = parsed_status
        self.operation = operation
        self.source_revisions = source_revisions
        self.target_revision = target_revision
        self.policy_id = policy_id
        self.position_bound = pos_b
        self.angular_bound = ang_b
        self.curvature_bound = curv_b
        self.minimum_jacobian_lower_bound = jac_b
        self.regularity_certified = regularity_certified
        self.non_self_intersection_certified = non_self_intersection_certified
        self.differentiable_fixed_topology = differentiable_fixed_topology
        self.reason = reason
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "certified-approximation-evidence",
                "status": parsed_status,
                "operation": operation,
                "source_revisions": source_revisions,
                "target_revision": target_revision,
                "policy_id": policy_id,
                "position_bound": pos_b,
                "angular_bound": ang_b,
                "curvature_bound": curv_b,
                "minimum_jacobian_lower_bound": jac_b,
                "regularity_certified": regularity_certified,
                "non_self_intersection_certified": non_self_intersection_certified,
                "differentiable_fixed_topology": differentiable_fixed_topology,
                "reason": reason,
            }
        )

    @checked
    def within_policy(self, policy: CertifiedApproximationPolicy, /) -> bool:
        """Return whether certified bounds satisfy every requirement of policy."""
        if self.status != "certified":
            return False
        if policy.mode == "exact_only" and (
            self.position_bound > 0.0
            or self.angular_bound > 0.0
            or (self.curvature_bound is not None and self.curvature_bound > 0.0)
        ):
            return False
        if self.position_bound > policy.position_tolerance:
            return False
        if policy.required_continuity in ("G1", "G2") and (
            self.angular_bound > policy.angular_tolerance
        ):
            return False
        if policy.required_continuity == "G2":
            if self.curvature_bound is None:
                return False
            if (
                policy.curvature_tolerance is not None
                and self.curvature_bound > policy.curvature_tolerance
            ):
                return False
        elif policy.curvature_tolerance is not None:
            if (
                self.curvature_bound is None
                or self.curvature_bound > policy.curvature_tolerance
            ):
                return False
        if policy.require_regularity_proof and (
            not self.regularity_certified or not (self.minimum_jacobian_lower_bound > 0.0)
        ):
            return False
        if (
            policy.require_non_self_intersection_proof
            and not self.non_self_intersection_certified
        ):
            return False
        return True


__all__ = [
    "CertifiedApproximationContinuity",
    "CertifiedApproximationEvidence",
    "CertifiedApproximationMode",
    "CertifiedApproximationPolicy",
    "CertifiedApproximationStatus",
]
