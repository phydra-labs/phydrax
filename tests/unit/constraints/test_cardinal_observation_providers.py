#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.axes as cx
from phydrax._frozendict import frozendict
from phydrax.domain import Interval1d, PointBatch, SampleLayout
from phydrax.enforcement._cardinal import (
    _validate_distinct_anchors,
    CompactCardinalCorrectionProvider,
    IDWCardinalCorrectionProvider,
)
from phydrax.enforcement._observation import PointObservationAction


def _point_batch(domain: Interval1d, coordinates: Any) -> PointBatch:
    structure = SampleLayout((("x",),)).canonicalize(domain.labels)
    axis_names = structure.axis_names
    assert axis_names is not None
    points = jnp.asarray(coordinates, dtype="float64").reshape((-1, 1))
    return PointBatch(
        points=frozendict({"x": cx.AxisArray(points, dims=(axis_names[0], None))}),
        structure=structure,
    )


def test_point_observation_returns_exact_finite_values_and_selected_components() -> None:
    domain = Interval1d(-1.0, 2.0)
    batch = _point_batch(domain, [-1.0, 0.25, 2.0])

    @domain.Function("x")
    def field(x: Any) -> Any:
        return jnp.asarray((2.0 * x[0] - 1.0, x[0] ** 2 + 3.0, -x[0]))

    action = PointObservationAction("u", batch, components=(2, 0))
    observed = action.apply({"u": field})

    np.testing.assert_allclose(
        observed,
        np.asarray(((1.0, -3.0), (-0.25, -0.5), (-2.0, 3.0))),
        rtol=0.0,
        atol=1.0e-12,
    )
    assert action.observation_count == 3
    assert action.evidence.components == (2, 0)
    assert action.evidence.exact_scope == "finite_restriction"


def test_cardinal_point_observations_use_declared_support_and_interpolation() -> None:
    for provider_type in (
        IDWCardinalCorrectionProvider,
        CompactCardinalCorrectionProvider,
    ):
        domain = Interval1d(0.0, 1.0)
        anchors = _point_batch(domain, [0.0, 0.3, 1.0])
        observation = PointObservationAction("u", anchors)
        provider = provider_type(
            observation,
            domain,
            support_radius=0.45,
            snap_tolerance_squared=0.0,
        )
        residual = jnp.asarray([1.5, -2.0, 4.25])

        correction = provider.candidate_action().lift(residual)[0]

        np.testing.assert_allclose(
            correction(anchors).data,
            residual,
            rtol=0.0,
            atol=1.0e-12,
        )
        assert provider.evidence.restriction_scope == "exact_finite_observations"
        assert not provider.evidence.interpolation_exact_off_support


def test_cardinal_observation_operator_preserves_transpose_pairing() -> None:
    domain = Interval1d(0.0, 1.0)
    anchors = _point_batch(domain, [0.0, 0.5, 1.0])
    observation = PointObservationAction("velocity", anchors, components=(2, 0))
    provider = IDWCardinalCorrectionProvider(observation, domain)
    residual = jnp.asarray(
        [
            [10.0, -1.0],
            [20.0, -2.0],
            [30.0, -3.0],
        ]
    )

    correction = provider.candidate_action(output_width=4).lift(residual)[0]

    np.testing.assert_allclose(
        correction(anchors).data,
        np.asarray(
            [
                [-1.0, 0.0, 10.0, 0.0],
                [-2.0, 0.0, 20.0, 0.0],
                [-3.0, 0.0, 30.0, 0.0],
            ]
        ),
        rtol=0.0,
        atol=1.0e-12,
    )
    for provider_type in (
        IDWCardinalCorrectionProvider,
        CompactCardinalCorrectionProvider,
    ):
        domain = Interval1d(0.0, 1.0)
        duplicate_anchors = _point_batch(domain, [0.0, 0.5, 0.5])
        observation = PointObservationAction("u", duplicate_anchors)

        with pytest.raises(ValueError, match="pairwise distinct"):
            provider_type(observation, domain)


def test_cardinal_observation_global_idw_retains_envelope_evidence() -> None:
    domain = Interval1d(0.0, 2.0)
    anchors = _point_batch(domain, [0.0, 2.0])
    query = _point_batch(domain, [1.0])
    observation = PointObservationAction("u", anchors)
    provider = IDWCardinalCorrectionProvider(
        observation,
        domain,
        source_index=jnp.asarray([0, 1]),
        envelope_enabled=(False, True),
        envelope_scale=jnp.asarray([1.0, 0.5]),
        snap_tolerance_squared=0.0,
    )

    correction = provider.candidate_action().lift(jnp.asarray([0.0, 2.0]))[0]

    np.testing.assert_allclose(
        correction(query).data,
        np.asarray([np.exp(-4.0)]),
        rtol=0.0,
        atol=1.0e-7,
    )
    assert provider.evidence.uses_envelopes
    assert provider.evidence.extension_scope == "global_idw"
    assert not provider.evidence.local_support


@pytest.mark.parametrize(
    "coordinates",
    [
        ((0.0, 2.0), (1.0, 2.0), (-0.0, 2.0)),
        ((0.0, 2.0), (0.0, 3.0), (1.0, 2.0)),
        ((np.nan, 0.0), (np.nan, 0.0), (1.0, 0.0)),
        ((np.inf, 2.0), (1.0, 2.0), (np.inf, 2.0)),
        ((0.0, 0.0),),
    ],
)
def test_anchor_distinctness_matches_dense_reference(
    coordinates: tuple[tuple[float, float], ...],
) -> None:
    values = np.asarray(coordinates, dtype=np.float64)
    count = values.shape[0]
    repeated = np.any(
        np.all(values[:, None] == values[None, :], axis=-1)
        & ~np.eye(count, dtype=np.bool_)
    )
    anchors = (jnp.asarray(values[:, 0]), jnp.asarray(values[:, 1:]))
    if repeated:
        with pytest.raises(ValueError, match="pairwise distinct"):
            _validate_distinct_anchors(anchors, count)
    else:
        _validate_distinct_anchors(anchors, count)
