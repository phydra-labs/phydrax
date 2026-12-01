from fractions import Fraction
from typing import assert_type

from phydrax import algebraic, linalg, metrix, operators, topology
from phydrax.domain import DomainFunction


resources = linalg.ExactProofResources(max_dimension=8)
assert_type(resources.fraction("0.1"), Fraction)
resources.fraction(0.1)  # ty: ignore[invalid-argument-type]


def receipt_types(
    receipt: linalg.LinearSolveEnclosure, branch: algebraic.PolynomialBranchResult
) -> None:
    assert_type(receipt.primal, linalg.FamilyEnclosure | None)
    assert_type(receipt.status, linalg.LinearSolveEnclosureStatus)
    assert_type(branch.stop_reason, algebraic.PolynomialBranchStop)


def charge_field(observation: operators.NoetherBalance) -> None:
    assert_type(observation.charge, DomainFunction)


metrix.StereographicSpaceForm("two")  # ty: ignore[invalid-argument-type]
topology.IntegralSheafRestriction(1, 0, ((Fraction(1, 2),),))  # ty: ignore[invalid-argument-type]
