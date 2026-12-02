from decimal import (
    Decimal,
    localcontext,
    MAX_PREC,
    Overflow,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
)
from fractions import Fraction

import pytest

from phydrax.linalg import (
    certify_interval_psd,
    DecimalInterval,
    evaluate_interval_polynomial,
)


_JUST_ABOVE_ONE = Decimal("1.000000000000000000000000000001")


@pytest.mark.parametrize(
    ("ambient_precision", "rounding"),
    [(3, ROUND_HALF_EVEN), (9, ROUND_FLOOR), (60, ROUND_CEILING)],
)
def test_interval_abs_negation_and_cancellation_keep_exact_endpoints(
    ambient_precision: int, rounding: str
) -> None:
    with localcontext(prec=ambient_precision, rounding=rounding):
        interval = DecimalInterval(1, _JUST_ABOVE_ONE, precision=18)
        negated = -interval
        difference = interval - _JUST_ABOVE_ONE
        reversed_difference = _JUST_ABOVE_ONE - interval
        assert interval.abs_upper() == negated.abs_upper() == _JUST_ABOVE_ONE
        assert negated.lower == Decimal("-1.000000000000000000000000000001")
        assert negated.upper == -1
        assert difference.lower == Decimal("-1e-30")
        assert difference.upper == 0
        assert reversed_difference.lower == 0
        assert reversed_difference.upper == Decimal("1e-30")


@pytest.mark.parametrize(
    ("ambient_precision", "rounding"),
    [(3, ROUND_HALF_EVEN), (9, ROUND_FLOOR), (60, ROUND_CEILING)],
)
@pytest.mark.parametrize("precision", [18, 80])
def test_interval_psd_does_not_round_tiny_negative_direction_to_zero(
    ambient_precision: int, rounding: str, precision: int
) -> None:
    # The (1, -1) direction has quadratic form 2 - 2*off_diagonal < 0.
    assert 2 - 2 * Fraction(_JUST_ABOVE_ONE) == Fraction(-2, 10**30)
    with localcontext(prec=ambient_precision, rounding=rounding):
        certificate = certify_interval_psd(
            ((1, _JUST_ABOVE_ONE), (_JUST_ABOVE_ONE, 1)), precision=precision
        )
    assert certificate.symmetric
    assert certificate.lower_margin <= Decimal("-1e-30")
    assert not certificate.positive_semidefinite


def test_interval_psd_row_radius_accumulates_upward() -> None:
    epsilon = Decimal("1e-30")
    with localcontext(prec=18, rounding=ROUND_HALF_EVEN):
        certificate = certify_interval_psd(
            ((1, 1, epsilon), (1, 2, 0), (epsilon, 0, 1)), precision=18
        )
    assert certificate.lower_margin <= Decimal("-1e-30")
    assert not certificate.positive_semidefinite


def test_matching_nondegenerate_boxes_certify_only_symmetric_realizations() -> None:
    diagonal = DecimalInterval("0.75", "1.5")
    off_diagonal = DecimalInterval("-0.4", "0.5")
    with localcontext(prec=4, rounding=ROUND_FLOOR):
        result = certify_interval_psd(
            ((diagonal, off_diagonal), (off_diagonal, diagonal))
        )
    assert result.symmetric
    assert result.positive_semidefinite
    assert result.lower_margin == Decimal("0.25")
    # Unequal entries can independently be sampled from those same mirrored boxes.
    assert off_diagonal.contains("-0.4") and off_diagonal.contains("0.5")
    nonsymmetric = certify_interval_psd(((diagonal, "-0.4"), ("0.5", diagonal)))
    assert not nonsymmetric.symmetric
    assert not nonsymmetric.positive_semidefinite


def test_interval_psd_zero_margin_is_sufficient() -> None:
    certificate = certify_interval_psd(((1, -1), (-1, 1)))
    assert certificate.lower_margin == 0
    assert certificate.positive_semidefinite


def test_interval_psd_abstains_on_a_positive_rank_one_form_outside_its_criterion() -> (
    None
):
    # This is (1, 2).T @ (1, 2) but the first Gershgorin row crosses zero.
    certificate = certify_interval_psd(((1, 2), (2, 4)))
    assert certificate.lower_margin == -1
    assert not certificate.positive_semidefinite


def test_interval_float_inputs_keep_their_established_decimal_meaning() -> None:
    assert DecimalInterval.point(0.1).lower == Decimal("0.1")


@pytest.mark.parametrize("precision", [17, MAX_PREC + 1], ids=["too-low", "too-high"])
def test_interval_psd_checks_precision_for_prebuilt_intervals(precision: int) -> None:
    point = DecimalInterval.point(1)
    with pytest.raises(ValueError, match="precision"):
        certify_interval_psd(((point,),), precision=precision)


def test_interval_horner_checks_precision_for_prebuilt_intervals() -> None:
    point = DecimalInterval.point(1)
    with pytest.raises(ValueError, match="precision"):
        evaluate_interval_polynomial((point,), point, precision=17)


def test_interval_psd_refuses_directed_overflow_even_without_ambient_trap() -> None:
    with localcontext(Emax=2) as context:
        context.traps[Overflow] = False
        with pytest.raises(ValueError, match="finite arithmetic"):
            certify_interval_psd(((1000,),), precision=18)


@pytest.mark.parametrize("entry", ["NaN", "Infinity", "-Infinity"])
def test_interval_psd_refuses_nonfinite_input(entry: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        certify_interval_psd(((entry,),))


def test_interval_exponentiation_does_not_overflow_an_unused_square() -> None:
    with localcontext(Emax=2):
        value = DecimalInterval.point(100)
        assert value**1 == value
        assert (value**0).contains(1)
        assert (value**-1).contains("0.01")
        with pytest.raises(Overflow):
            value**2
        with pytest.raises(TypeError):
            value**1.5  # ty: ignore[unsupported-operator]
