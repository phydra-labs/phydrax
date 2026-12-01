#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import numpy as np
import pytest

from phydrax.algebraic._exact_integer import (
    _IntegerWork,
    _smith_reduce,
    exact_integer_determinant,
    smith_normal_decomposition,
)


def test_exact_integer_determinant_tracks_row_swaps_and_orientation() -> None:
    # A transposition and a cyclic permutation have independent sign meaning.
    assert exact_integer_determinant(((0, 1, 0), (1, 0, 0), (0, 0, 1))) == -1
    assert exact_integer_determinant(((0, 0, 1), (1, 0, 0), (0, 1, 0))) == 1
    # Requires a pivot swap after the first elimination step.
    assert exact_integer_determinant(((1, 2, 3), (2, 4, 7), (1, 3, 3))) == -1
    assert exact_integer_determinant(np.asarray(((2, 1), (7, 4)), dtype=np.int64)) == 1


def test_exact_integer_determinant_is_arbitrary_precision() -> None:
    large = 10**30
    # det = large * (large + 1) - large * large = large, exceeding int64.
    value = exact_integer_determinant(((large, large), (large, large + 1)))
    assert value == large
    assert isinstance(value, int)


def test_exact_integer_determinant_returns_zero_for_singular_matrices() -> None:
    assert exact_integer_determinant(((1, 2, 3), (2, 4, 6), (0, 1, 5))) == 0
    assert exact_integer_determinant(((0, 0), (0, 3))) == 0


@pytest.mark.parametrize(
    "values",
    (((1.0, 0.0), (0.0, 1.0)), ((True, False), (False, True))),
    ids=("float", "bool"),
)
def test_exact_integer_determinant_refuses_non_integer_kinds(values: object) -> None:
    with pytest.raises(TypeError, match="integer"):
        exact_integer_determinant(values)  # ty: ignore[invalid-argument-type]


def test_exact_integer_determinant_refuses_nonsquare_matrices() -> None:
    with pytest.raises(ValueError, match="square"):
        exact_integer_determinant(((1, 2, 3), (4, 5, 6)))


def test_smith_trace_replays_unimodular_transforms() -> None:
    original = np.asarray(((0, -6, 0), (4, 0, 0)), dtype=object)
    diagonal, rows, columns = smith_normal_decomposition(original)
    np.testing.assert_array_equal(diagonal, ((2, 0, 0), (0, 12, 0)))
    np.testing.assert_array_equal(rows @ original @ columns, diagonal)

    work = _IntegerWork(256, 1000, 16, RuntimeError)
    result = _smith_reduce(
        original, work=work, left_inverse=True, right_inverse=True, record=True
    )
    replay = _smith_reduce(
        original,
        work=_IntegerWork(256, 1000, 16, RuntimeError),
        left_inverse=True,
        right_inverse=True,
        replay=result.trace,
    )
    assert replay.left_inverse is not None and replay.right_inverse is not None
    np.testing.assert_array_equal(replay.left @ original @ replay.right, diagonal)
    np.testing.assert_array_equal(replay.left @ replay.left_inverse, np.eye(2))
    np.testing.assert_array_equal(replay.right @ replay.right_inverse, np.eye(3))
    assert replay.rank == 2
    with pytest.raises(ValueError, match="did not produce Smith form"):
        _smith_reduce(original, replay=())
    with pytest.raises(ValueError, match="Invalid elementary Smith"):
        _smith_reduce(original, replay=((2, 0, 0, 1),))
