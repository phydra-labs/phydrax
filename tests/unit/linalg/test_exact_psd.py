from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from phydrax.linalg import (
    certify_exact_psd,
    ExactProofResourceError,
    ExactProofResources,
    ExactPSDCertificate,
    verify_exact_psd,
)
from phydrax.linalg._exact_psd import _certificate_id


_RANK_ONE = ((1, 2), (2, 4))
_ZERO = ((0, 0), (0, 0))
_COUPLED_ZERO_PIVOT = ((0, 1), (1, 0))


def _gram_product(certificate: ExactPSDCertificate) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(
            sum(
                (
                    weight * row[i] * row[j]
                    for row, weight in zip(
                        certificate.factor_rows, certificate.weights, strict=True
                    )
                ),
                Fraction(0),
            )
            for j in range(certificate.dimension)
        )
        for i in range(certificate.dimension)
    )


def _reseal(certificate: ExactPSDCertificate) -> ExactPSDCertificate:
    return replace(
        certificate,
        certificate_id=_certificate_id(
            certificate.matrix_id,
            certificate.factor_rows,
            certificate.weights,
            certificate.negative_direction,
        ),
    )


def test_exact_psd_certifies_rank_one_without_diagonal_dominance() -> None:
    certificate = certify_exact_psd(_RANK_ONE)
    assert certificate.positive_semidefinite
    assert certificate.negative_direction is None
    assert len(certificate.weights) == len(certificate.factor_rows) == 1
    assert certificate.weights[0] > 0
    assert _gram_product(certificate) == _RANK_ONE
    assert verify_exact_psd(_RANK_ONE, certificate)


def test_exact_psd_certifies_zero_rank() -> None:
    certificate = certify_exact_psd(_ZERO)
    assert certificate.positive_semidefinite
    assert certificate.weights == certificate.factor_rows == ()
    assert _gram_product(certificate) == _ZERO
    assert verify_exact_psd(_ZERO, certificate)


@pytest.mark.parametrize(
    "matrix",
    [
        _COUPLED_ZERO_PIVOT,
        ((2, 2, 1), (2, 2, 2), (1, 2, 3)),
        ((1, 2), (2, 3)),
    ],
    ids=["coupled-zero-pivot", "coupled-zero-pivot-after-elimination", "negative-pivot"],
)
def test_exact_psd_returns_a_negative_direction_in_original_coordinates(
    matrix: tuple[tuple[int, ...], ...],
) -> None:
    certificate = certify_exact_psd(matrix)
    assert not certificate.positive_semidefinite
    assert certificate.weights == certificate.factor_rows == ()
    vector = certificate.negative_direction
    assert vector is not None
    assert len(vector) == len(matrix)
    assert (
        sum(
            vi * entry * vj
            for vi, row in zip(vector, matrix, strict=True)
            for entry, vj in zip(row, vector, strict=True)
        )
        < 0
    )
    assert verify_exact_psd(matrix, certificate)


def test_exact_psd_uses_canonical_rational_identities() -> None:
    rational = ((Fraction(1, 2), Fraction(-3, 4)), (Fraction(-3, 4), Fraction(9, 8)))
    same = (("5e-1", "-3/4"), (Decimal("-0.7500"), "1.12500"))
    certificate = certify_exact_psd(rational)
    assert certificate.positive_semidefinite
    assert _gram_product(certificate) == rational
    assert certify_exact_psd(same) == certificate
    assert verify_exact_psd(same, certificate)


def test_exact_psd_certifies_a_permuted_basis_with_a_null_coordinate() -> None:
    half = Fraction(1, 2)
    matrix = ((0, 0, 0), (0, 1, half), (0, half, 2))
    original = certify_exact_psd(matrix)
    order = (1, 0, 2)
    permuted = tuple(tuple(matrix[i][j] for j in order) for i in order)
    certificate = certify_exact_psd(permuted)
    assert certificate.positive_semidefinite
    assert _gram_product(certificate) == permuted
    assert len(certificate.weights) == 2
    assert verify_exact_psd(permuted, certificate)
    assert not verify_exact_psd(permuted, original)


def test_negative_witness_is_bound_to_the_source_it_refutes() -> None:
    certificate = certify_exact_psd(_COUPLED_ZERO_PIVOT)
    assert not verify_exact_psd(((0, 2), (2, 0)), certificate)


@pytest.mark.parametrize(
    ("matrix", "error"),
    [
        ((), "square"),
        (((1, 2),), "square"),
        (((1, 0), (1, 1)), "symmetric"),
        ((("NaN",),), "finite"),
        ((("not-a-number",),), "decimal|finite"),
    ],
    ids=["empty", "ragged", "nonsymmetric", "nonfinite", "malformed-scalar"],
)
def test_exact_psd_refuses_invalid_mathematical_input(
    matrix: tuple[tuple[int | str, ...], ...], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        certify_exact_psd(matrix)
    certificate = certify_exact_psd(((1,),))
    with pytest.raises(ValueError, match=error):
        verify_exact_psd(matrix, certificate)


def test_exact_psd_does_not_admit_binary_floats() -> None:
    with pytest.raises(TypeError, match="exact|Exact"):
        certify_exact_psd(((0.5,),))  # ty: ignore[invalid-argument-type]


def test_exact_psd_does_not_admit_boolean_scalars() -> None:
    with pytest.raises(TypeError, match="Boolean"):
        certify_exact_psd(((True,),))


@pytest.mark.parametrize("entry", ["1e100000000", "1e-100000000"])
def test_exact_psd_refuses_before_expanding_an_oversized_decimal_exponent(
    entry: str,
) -> None:
    with pytest.raises(ExactProofResourceError, match="bits.*limit"):
        certify_exact_psd(((entry,),))
    certificate = certify_exact_psd(((1,),))
    with pytest.raises(ExactProofResourceError, match="bits.*limit"):
        verify_exact_psd(((entry,),), certificate)


def test_exact_psd_admits_dimensions_before_decoding_entries() -> None:
    with pytest.raises(ExactProofResourceError, match="dimension.*limit"):
        certify_exact_psd(
            (("1e100000000", 0), (0, 1)), resources=ExactProofResources(max_dimension=1)
        )


def test_exact_psd_admits_workspace_before_decoding_entries() -> None:
    with pytest.raises(ExactProofResourceError, match="entries.*limit"):
        certify_exact_psd(
            (("1e100000000", 0), (0, 1)),
            resources=ExactProofResources(max_workspace_entries=3),
        )


def test_exact_psd_refuses_an_oversized_elimination_intermediate() -> None:
    with pytest.raises(ExactProofResourceError, match="bits.*limit"):
        certify_exact_psd(((1, 200), (200, 1)), resources=ExactProofResources(max_bits=8))


def test_exact_psd_admitted_bigints_have_source_ids() -> None:
    matrix = ((-(1 << 15000),),)
    resources = ExactProofResources(max_bits=32768)
    certificate = certify_exact_psd(matrix, resources=resources)
    assert not certificate.positive_semidefinite
    assert verify_exact_psd(matrix, certificate, resources=resources)


def test_replay_can_refuse_a_valid_witness_when_workspace_is_insufficient() -> None:
    certificate = certify_exact_psd(_RANK_ONE)
    with pytest.raises(ExactProofResourceError, match="entries.*limit"):
        verify_exact_psd(
            _RANK_ONE,
            certificate,
            resources=ExactProofResources(max_workspace_entries=20),
        )


def test_replay_accepts_an_alternate_exact_gram_witness() -> None:
    certificate = certify_exact_psd(_RANK_ONE)
    equivalent = _reseal(
        replace(
            certificate,
            factor_rows=((Fraction(1, 2), Fraction(1)),),
            weights=(Fraction(4),),
        )
    )
    assert equivalent != certificate
    assert _gram_product(equivalent) == _RANK_ONE
    assert verify_exact_psd(_RANK_ONE, equivalent)


def test_replay_refuses_a_resealed_changed_factor() -> None:
    certificate = certify_exact_psd(_RANK_ONE)
    forged = _reseal(replace(certificate, factor_rows=((Fraction(1), Fraction(3)),)))
    assert not verify_exact_psd(_RANK_ONE, forged)


def test_replay_refuses_a_resealed_changed_weight() -> None:
    certificate = certify_exact_psd(_RANK_ONE)
    forged = _reseal(replace(certificate, weights=(Fraction(2),)))
    assert not verify_exact_psd(_RANK_ONE, forged)


def test_replay_requires_positive_weights_even_if_the_gram_product_is_correct() -> None:
    certificate = certify_exact_psd(_ZERO)
    forged = _reseal(
        replace(
            certificate, factor_rows=((Fraction(1), Fraction(1)),), weights=(Fraction(0),)
        )
    )
    assert _gram_product(forged) == _ZERO
    assert not verify_exact_psd(_ZERO, forged)


def test_replay_refuses_a_resealed_nonnegative_direction() -> None:
    certificate = certify_exact_psd(_COUPLED_ZERO_PIVOT)
    forged = _reseal(replace(certificate, negative_direction=(Fraction(1), Fraction(1))))
    assert not verify_exact_psd(_COUPLED_ZERO_PIVOT, forged)


def test_replay_refuses_a_resealed_wrong_factor_extent() -> None:
    certificate = certify_exact_psd(_RANK_ONE)
    forged = _reseal(replace(certificate, factor_rows=((Fraction(1),),)))
    assert not verify_exact_psd(_RANK_ONE, forged)


def test_replay_refuses_noncanonical_weight_objects() -> None:
    class FractionSubclass(Fraction):
        pass

    certificate = certify_exact_psd(_RANK_ONE)
    forged = _reseal(replace(certificate, weights=(FractionSubclass(1),)))
    assert not verify_exact_psd(_RANK_ONE, forged)
