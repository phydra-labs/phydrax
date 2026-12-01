from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from phydrax.linalg import ExactProofResourceError, ExactProofResources


@pytest.mark.parametrize(
    "source", ["1e100000000", Decimal("-1e-100000000")], ids=["numerator", "denominator"]
)
def test_decimal_expansion_requires_admitted_bits(source: str | Decimal) -> None:
    with pytest.raises(ExactProofResourceError, match="integer bits"):
        ExactProofResources(max_bits=64).fraction(source)


def test_rational_witness_preserves_input_precision() -> None:
    resources = ExactProofResources()
    with localcontext() as ctx:
        ctx.prec = 2
        assert resources.fraction(Decimal("0.10000000000000001")) == Fraction(
            10000000000000001, 10**17
        )
        assert resources.fraction("-2/3") == Fraction(-2, 3)


def test_exact_lifted_product_bounds_denominator_growth() -> None:
    row = (Fraction(1, 17), Fraction(1, 19), Fraction(1, 23))
    unit = tuple((Fraction(1),) for _ in row)
    assert ExactProofResources().matmul((row,), unit) == ((sum(row, Fraction(0)),),)
    with pytest.raises(ExactProofResourceError, match="integer bits"):
        ExactProofResources(max_bits=10).matmul((row,), unit)


def test_denominator_growth_refuses_before_cancellation() -> None:
    resources = ExactProofResources(max_bits=12)
    first, second = Fraction(1, 127), Fraction(1, 251)
    with pytest.raises(ExactProofResourceError, match="integer bits"):
        resources.add(first, second)
