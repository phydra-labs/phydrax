#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from dataclasses import replace
from fractions import Fraction
from typing import NoReturn

import pytest

from phydrax import algebraic
from phydrax.linalg._exact_proof_resources import (
    ExactProofResourceError,
    ExactProofResources,
)
from phydrax.linalg._results import LinearSolveStatus


def _coupled(
    coefficient: Fraction = Fraction(-1),
) -> algebraic.ExactSparsePolynomialSystem:
    # In source order (t, y, x): x - t = 0, y - x**2 = 0.
    return algebraic.ExactSparsePolynomialSystem.from_coo(
        ("t", "y", "x"),
        ("force", "deformation"),
        (0, 0, 1, 1),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, 2)),
        (1, coefficient, 1, -1),
    )


def _track_coupled(
    system: algebraic.ExactSparsePolynomialSystem, start: int = 0, target: int = 1, /
) -> algebraic.PolynomialBranchResult:
    half = Fraction(1, 128)
    return algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x", "y"),
        start=start,
        target=target,
        initial_box=(
            (start - half, start + half),
            (start * start - half, start * start + half),
        ),
        maximum_step="1/8",
    )


def _collision() -> algebraic.ExactSparsePolynomialSystem:
    return algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "t"), ("force",), (0, 0), ((2, 0), (0, 2)), (1, -1), algebraic.ZZ
    )


def _track_collision(
    system: algebraic.ExactSparsePolynomialSystem, /
) -> algebraic.PolynomialBranchResult:
    return algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x",),
        start=1,
        target=-1,
        initial_box=(("63/64", "65/64"),),
        maximum_step=1,
        maximum_attempts=16,
    )


@pytest.mark.parametrize(("start", "target"), ((0, 1), (1, 0)))
def test_coupled_branch_proves_every_parameter_and_sensitivity(
    start: int, target: int
) -> None:
    system = _coupled()
    result = _track_coupled(system, start, target)
    assert result.complete
    assert result.stop_reason is algebraic.PolynomialBranchStop.TARGET_REACHED
    assert result.proved_until == target
    assert algebraic.verify_polynomial_branch(_coupled(), result)
    assert algebraic.verify_polynomial_branch_membership(
        system, result, "1/3", ("1/3", "1/9")
    )
    assert not algebraic.verify_polynomial_branch_membership(
        system, result, "1/3", ("1/3", "0.111111111111")
    )
    assert not algebraic.verify_polynomial_branch_membership(
        system, result, "-1/3", ("-1/3", "1/9")
    )
    current = Fraction(start)
    for segment in result.segments:
        assert segment.start == current
        assert (segment.end - segment.start) * (target - start) > 0
        assert abs(segment.end - segment.start) <= Fraction(1, 8)
        lo, hi = sorted((segment.start, segment.end))
        # On this nonnegative parameter interval, x=t, y=t**2 and both
        # sensitivities attain extrema at the endpoints. This checks whole ranges.
        for box in (segment.tube, segment.taylor_enclosure):
            assert box[0][0] <= lo <= hi <= box[0][1]
            assert box[1][0] <= lo**2 <= hi**2 <= box[1][1]
        assert segment.sensitivity[0][0] <= 1 <= segment.sensitivity[0][1]
        assert segment.sensitivity[1][0] <= 2 * lo <= 2 * hi <= segment.sensitivity[1][1]
        x, y = segment.endpoint.enclosure
        assert x[0] <= segment.end <= x[1]
        assert y[0] <= segment.end**2 <= y[1]
        current = segment.end
    assert current == target


def test_explicit_unknown_order_controls_boxes_and_membership() -> None:
    system = _coupled()
    result = algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("y", "x"),
        start=Fraction(1, 2),
        target=Fraction(3, 4),
        initial_box=(("1/4", "1/4"), ("1/2", "1/2")),
        maximum_step="1/8",
    )
    assert result.complete and algebraic.verify_polynomial_branch(system, result)
    assert not algebraic.verify_polynomial_branch(
        system, replace(result, unknowns=("x", "y"))
    )
    assert algebraic.verify_polynomial_branch_membership(
        system, result, "2/3", ("4/9", "2/3")
    )
    assert not algebraic.verify_polynomial_branch_membership(
        system, result, "2/3", ("2/3", "4/9")
    )


def test_collision_only_proves_regular_prefix_and_cannot_jump_branch() -> None:
    system = _collision()
    result = _track_collision(system)
    assert result == _track_collision(system)
    assert not result.complete and len(result.segments) > 0
    assert result.attempts == result.maximum_attempts > len(result.segments)
    assert result.stop_reason is algebraic.PolynomialBranchStop.ATTEMPT_LIMIT
    assert result.proved_until is not None and 0 < result.proved_until < 1
    assert algebraic.verify_polynomial_branch(system, result)
    assert algebraic.verify_polynomial_branch_membership(
        system, result, result.proved_until, (result.proved_until,)
    )
    assert not algebraic.verify_polynomial_branch_membership(
        system, result, result.proved_until, (-result.proved_until,)
    )
    assert not algebraic.verify_polynomial_branch_membership(system, result, 0, (0,))
    for segment in result.segments:
        assert 0 < segment.end < segment.start
        assert segment.tube[0][0] > 0
        assert segment.sensitivity[0][0] <= 1 <= segment.sensitivity[0][1]


@pytest.mark.parametrize("target", (1, 2))
def test_zero_attempts_still_checks_the_start(target: int) -> None:
    system = _collision()
    result = algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x",),
        start=1,
        target=target,
        initial_box=((1, 1),),
        maximum_step=1,
        maximum_attempts=0,
    )
    assert result.attempts == 0 and result.segments == ()
    assert result.proved_until == 1
    assert result.complete == (target == 1)
    assert result.stop_reason is (
        algebraic.PolynomialBranchStop.TARGET_REACHED
        if target == 1
        else algebraic.PolynomialBranchStop.ATTEMPT_LIMIT
    )
    assert algebraic.verify_polynomial_branch(system, result)
    assert algebraic.verify_polynomial_branch_membership(system, result, 1, (1,))
    assert not algebraic.verify_polynomial_branch_membership(system, result, 2, (2,))


def test_start_proof_uses_exact_coefficients_and_rebinds_to_the_source() -> None:
    one_third = Fraction(1, 3)
    rounded = Fraction(float(one_third))
    assert rounded != one_third
    system = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "t"), ("force",), (0, 0), ((1, 0), (0, 0)), (1, -one_third)
    )
    exact = algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x",),
        start=0,
        target=0,
        initial_box=((one_third, one_third),),
        maximum_step=1,
    )
    assert exact.complete and algebraic.verify_polynomial_branch(system, exact)
    assert algebraic.verify_polynomial_branch_membership(system, exact, 0, (one_third,))
    invalid = algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x",),
        start=0,
        target=0,
        initial_box=((rounded, rounded),),
        maximum_step=1,
    )
    assert invalid.stop_reason is algebraic.PolynomialBranchStop.INITIAL_ROOT_UNPROVED
    assert invalid.proved_until is None and not algebraic.verify_polynomial_branch(
        system, invalid
    )
    other = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "t"), ("force",), (0, 0), ((1, 0), (0, 0)), (1, -rounded)
    )
    assert not algebraic.verify_polynomial_branch(other, exact)


def test_replay_refuses_disconnection_reordering_and_forged_narrower_enclosures() -> None:
    system = _coupled()
    result = _track_coupled(system)
    assert result.complete and len(result.segments) > 2
    assert not algebraic.verify_polynomial_branch(_coupled(Fraction(-2)), result)
    first, second, *rest = result.segments
    assert not algebraic.verify_polynomial_branch(
        system, replace(result, segments=(second, first, *rest))
    )
    assert not algebraic.verify_polynomial_branch(
        system, replace(result, segments=(first, *rest))
    )
    x_box, (lo, hi) = first.endpoint.enclosure
    assert lo < hi
    narrowed = replace(first.endpoint, enclosure=(x_box, (lo, lo)))
    forged = replace(result, segments=(replace(first, endpoint=narrowed), second, *rest))
    assert not algebraic.verify_polynomial_branch(system, forged)
    assert not algebraic.verify_polynomial_branch_membership(system, forged, 0, (0, 0))
    slope_forged = replace(
        first, sensitivity=((Fraction(1), Fraction(1)), (Fraction(0), Fraction(0)))
    )
    assert not algebraic.verify_polynomial_branch(
        system, replace(result, segments=(slope_forged, second, *rest))
    )


def test_replay_refuses_a_contiguous_receipt_from_another_root() -> None:
    system = _collision()
    branches = tuple(
        algebraic.track_polynomial_branch(
            system,
            parameter="t",
            unknowns=("x",),
            start=1,
            target="3/4",
            initial_box=((root, root),),
            maximum_step="1/4",
        )
        for root in (1, -1)
    )
    positive, negative = branches
    assert all(branch.complete for branch in branches)
    assert all(algebraic.verify_polynomial_branch(system, branch) for branch in branches)
    assert not algebraic.verify_polynomial_branch(
        system, replace(positive, segments=negative.segments)
    )


def test_replay_succeeds_without_numerical_candidate_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system = _coupled()
    result = _track_coupled(system)

    def unavailable(*_args: object, **_kwargs: object) -> NoReturn:
        raise AssertionError("The replay tried to use the numerical polynomial.")

    monkeypatch.setattr(algebraic.SparsePolynomialSystem, "evaluate", unavailable)
    monkeypatch.setattr(algebraic.SparsePolynomialSystem, "jacobian", unavailable)
    assert algebraic.verify_polynomial_branch(system, result)
    assert algebraic.verify_polynomial_branch_membership(
        system, result, "1/3", ("1/3", "1/9")
    )


def test_native_solve_refusal_does_not_publish_a_root_proof() -> None:
    # Mathematically regular over Q, but the scale-invariant native LU rank
    # policy refuses a pivot that is below eps * n * max(|J|).
    scale = Fraction(1, 2**100)
    system = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "y", "t"),
        ("f", "g"),
        (0, 0, 1, 1),
        ((1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1)),
        (1, -1, scale, -scale),
    )
    result = algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x", "y"),
        start=1,
        target=1,
        initial_box=((1, 1), (1, 1)),
        maximum_step=1,
    )
    assert not result.complete and result.proved_until is None
    assert result.stop_reason is algebraic.PolynomialBranchStop.INITIAL_CANDIDATE_FAILED
    assert result.last_native_failure is LinearSolveStatus.SINGULAR
    assert not algebraic.verify_polynomial_branch(system, result)


def test_exact_resource_refusal_keeps_the_proved_start() -> None:
    system = _collision()
    reported = algebraic.track_polynomial_branch(
        system,
        parameter="t",
        unknowns=("x",),
        start=1,
        target="3/4",
        initial_box=((1, 1),),
        maximum_step="1/4",
        resources=ExactProofResources(max_bits=16),
    )
    assert reported.proved_until == 1 and not reported.complete
    assert reported.stop_reason is algebraic.PolynomialBranchStop.PROOF_RESOURCE_LIMIT
    assert algebraic.verify_polynomial_branch(system, reported)
    assert not algebraic.verify_polynomial_branch(
        system, reported, resources=ExactProofResources(max_workspace_entries=1)
    )


def test_finite_field_ambiguous_coordinates_and_inadmissible_dimension_are_rejected() -> (
    None
):
    finite = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "t"), ("f",), (0, 0), ((1, 0), (0, 1)), (1, -1), algebraic.GF(7)
    )
    with pytest.raises(ValueError, match="integer or rational"):
        _track_collision(finite)
    with pytest.raises(ValueError, match="exactly once"):
        algebraic.track_polynomial_branch(
            _coupled(),
            parameter="t",
            unknowns=("x", "x"),
            start=0,
            target=1,
            initial_box=((0, 0), (0, 0)),
            maximum_step=1,
        )
    with pytest.raises(ExactProofResourceError, match="dimension"):
        algebraic.track_polynomial_branch(
            _coupled(),
            parameter="t",
            unknowns=("x", "y"),
            start=0,
            target=1,
            initial_box=((0, 0), (0, 0)),
            maximum_step=1,
            resources=ExactProofResources(max_dimension=1),
        )
