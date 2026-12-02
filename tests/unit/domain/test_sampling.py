#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phydrax as phx
from phydrax._sampling import (
    derive_key,
    host_design_factory,
    materialize_design,
    SampleAddress,
)


def test_bounded_boundary_design_reports_impossible_filter() -> None:
    interval = phx.domain.Interval1d(0.0, 1.0)
    plan = phx.geometry.RejectionSamplingPlan(proposals_per_round=8, maximum_rounds=3)

    def inside(x: jax.Array) -> jax.Array:
        return (x[0] > 0.0) & (x[0] < 1.0)

    result = jax.jit(
        lambda k: interval.sample_boundary_result(8, where=inside, key=k, plan=plan)
    )(jr.key(2))
    assert not result.report.complete and not jnp.any(result.valid)
    assert (
        result.report.accepted == 0
        and result.report.proposed == 24
        and result.report.rounds == 3
    )
    with pytest.raises(Exception, match="exhausted its bounded proposal budget"):
        interval.sample_boundary(
            8, where=inside, key=jr.key(2), plan=plan
        ).block_until_ready()


def test_boundary_predicate_receives_the_reported_endpoint_despite_cancellation() -> None:
    interval = phx.domain.Interval1d(-(2.0**54), 1.0)
    plan = phx.geometry.RejectionSamplingPlan(proposals_per_round=12, maximum_rounds=16)

    def right(x: jax.Array) -> jax.Array:
        return x[0] == 1.0

    result = interval.sample_boundary_result(12, where=right, key=jr.key(3), plan=plan)
    assert result.report.complete and bool(jnp.all(result.points == 1.0))
    empty = interval.sample_boundary_result(0, where=right, key=jr.key(3), plan=plan)
    assert (
        empty.report.complete and empty.report.proposed == 0 and empty.report.rounds == 0
    )


def test_filtered_box_design_keeps_endpoint_sensitivity() -> None:
    from phydrax.domain._design_sampling import DesignSupport, sample_design

    lo, hi = jnp.asarray([0.0]), jnp.asarray([2.0])

    def draw(a: jax.Array, b: jax.Array) -> jax.Array:
        return sample_design(
            a,
            b,
            5,
            DesignSupport.INTERIOR,
            sampler="latin_hypercube",
            where=lambda p: p[0] >= 0.0,
            key=jr.key(9),
            plan=None,
        ).points

    value, tangent = jax.jvp(draw, (lo, hi), (jnp.zeros_like(lo), jnp.ones_like(hi)))
    np.testing.assert_allclose(tangent, value / 2.0, rtol=1e-12)
    assert np.all(np.asarray(value) >= 0.0) and np.all(np.asarray(value) <= 2.0)


def test_overflowing_box_widths_still_sample_finite_authoritative_faces() -> None:
    from phydrax.domain._design_sampling import DesignSupport, sample_design

    hi = jnp.asarray([1.6e308, 1.7e308])
    lo = -hi
    result = sample_design(
        lo,
        hi,
        32,
        DesignSupport.FACES,
        sampler="latin_hypercube",
        where=None,
        key=jr.key(11),
        plan=None,
    )
    assert bool(result.report.complete) and bool(jnp.all(jnp.isfinite(result.points)))
    assert bool(jnp.all(jnp.any((result.points == lo) | (result.points == hi), axis=1)))


def test_hammersley_sampler_is_deterministic_and_bounded() -> None:
    sample = host_design_factory("hammersley", dimension=3, seed=0)(16)
    repeat = host_design_factory("hammersley", dimension=3, seed=123)(16)
    assert sample.shape == (16, 3)
    assert np.all(sample >= 0.0)
    assert np.all(sample <= 1.0)
    assert np.allclose(sample, repeat)
    assert np.unique(sample, axis=0).shape[0] == 16


def test_hammersley_factory_rejects_incremental_extension() -> None:
    factory = host_design_factory("hammersley", dimension=3, seed=0)
    first = factory(4)

    assert first.shape == (4, 3)
    with pytest.raises(ValueError, match="count-dependent"):
        factory(4)


def test_hammersley_first_axis_is_stratified() -> None:
    sample = host_design_factory("hammersley", dimension=2, seed=0)(8)
    expected = (np.arange(1, 9) - 0.5) / 8.0
    assert np.allclose(sample[:, 0], expected)


def test_halton_and_sobol_plain_and_scrambled_sequences_are_distinct() -> None:
    references = {
        "halton": np.asarray(
            [
                [0.0, 0.0],
                [0.5, 1.0 / 3.0],
                [0.25, 2.0 / 3.0],
                [0.75, 1.0 / 9.0],
            ]
        ),
        "sobol": np.asarray(
            [
                [0.0, 0.0],
                [0.5, 0.5],
                [0.75, 0.25],
                [0.25, 0.75],
            ]
        ),
    }

    for name, expected in references.items():
        plain = host_design_factory(name, dimension=2, seed=1)(4)
        plain_other_seed = host_design_factory(name, dimension=2, seed=999)(4)
        scrambled_name = f"{name}_scrambled"
        scrambled = host_design_factory(scrambled_name, dimension=2, seed=7)(4)
        scrambled_repeat = host_design_factory(
            scrambled_name,
            dimension=2,
            seed=7,
        )(4)
        scrambled_other_seed = host_design_factory(
            scrambled_name,
            dimension=2,
            seed=8,
        )(4)

        assert plain.shape == scrambled.shape == (4, 2)
        assert np.all((plain >= 0.0) & (plain <= 1.0))
        assert np.all((scrambled >= 0.0) & (scrambled <= 1.0))
        assert np.allclose(plain, expected)
        assert np.array_equal(plain, plain_other_seed)
        assert np.array_equal(scrambled, scrambled_repeat)
        assert not np.array_equal(scrambled, scrambled_other_seed)
        assert not np.array_equal(plain, scrambled)


def test_qmc_materializer_preserves_scrambling_semantics() -> None:
    for name in ("halton", "sobol"):
        plain_first = np.asarray(
            materialize_design(name, count=8, dimension=3, key=jr.key(1))
        )
        plain_second = np.asarray(
            materialize_design(name, count=8, dimension=3, key=jr.key(2))
        )
        scrambled_name = f"{name}_scrambled"
        scrambled_first = np.asarray(
            materialize_design(
                scrambled_name,
                count=8,
                dimension=3,
                key=jr.key(3),
            )
        )
        scrambled_repeat = np.asarray(
            materialize_design(
                scrambled_name,
                count=8,
                dimension=3,
                key=jr.key(3),
            )
        )
        scrambled_second = np.asarray(
            materialize_design(
                scrambled_name,
                count=8,
                dimension=3,
                key=jr.key(4),
            )
        )

        assert np.array_equal(plain_first, plain_second)
        assert np.array_equal(scrambled_first, scrambled_repeat)
        assert not np.array_equal(scrambled_first, scrambled_second)
        assert not np.array_equal(plain_first, scrambled_first)


def test_typed_design_capabilities_and_random_access() -> None:
    design = phx.sampling.SobolDesign()
    capabilities = phx.sampling.design_capabilities(design)

    full = phx.sampling.materialize_design(
        design,
        count=8,
        dimension=3,
        key=None,
    )
    suffix = phx.sampling.materialize_design(
        design,
        count=5,
        dimension=3,
        key=None,
        start=3,
    )
    empty = phx.sampling.materialize_design(
        design,
        count=0,
        dimension=3,
        key=None,
    )

    assert capabilities.prefix_stable
    assert capabilities.random_access
    assert not capabilities.randomized
    assert not capabilities.factorwise_composable
    assert phx.sampling.design_capabilities(
        phx.sampling.LatinHypercubeDesign()
    ).factorwise_composable
    assert np.array_equal(suffix, full[3:])
    assert phx.sampling.design_signature(design) == "sobol"
    assert empty.shape == (0, 3)

    with pytest.raises(ValueError, match="start index"):
        phx.sampling.materialize_design(
            phx.sampling.LatinHypercubeDesign(),
            count=4,
            dimension=2,
            key=jr.key(0),
            start=1,
        )


def test_randomized_qmc_signature_binds_replay_configuration() -> None:
    base = phx.sampling.RandomizedQMCDesign(num_replicates=4)
    different_replicates = phx.sampling.RandomizedQMCDesign(num_replicates=8)
    arbitrary_count = phx.sampling.RandomizedQMCDesign(
        num_replicates=4,
        allow_arbitrary_count=True,
    )

    assert phx.sampling.design_signature(base) != phx.sampling.design_signature(
        different_replicates
    )
    assert phx.sampling.design_signature(base) != phx.sampling.design_signature(
        arbitrary_count
    )


def test_semantic_sample_addresses_are_stable_and_distinct() -> None:
    root = jr.key(11)
    address = SampleAddress(
        "domain",
        "paired-block",
        target=("x", "t"),
        role="sobol_scrambled",
    )
    repeat = SampleAddress(
        "domain",
        "paired-block",
        target=("x", "t"),
        role="sobol_scrambled",
    )
    other = SampleAddress(
        "domain",
        "paired-block",
        target=("x", "p"),
        role="sobol_scrambled",
    )
    other_operation = SampleAddress(
        "domain",
        "paired-block-transformed",
        target=("x", "t"),
        role="sobol_scrambled",
    )

    assert np.array_equal(
        jr.key_data(derive_key(root, address, 3)),
        jr.key_data(derive_key(root, repeat, 3)),
    )
    assert not np.array_equal(
        jr.key_data(derive_key(root, address, 3)),
        jr.key_data(derive_key(root, other, 3)),
    )
    assert not np.array_equal(
        jr.key_data(derive_key(root, address, 3)),
        jr.key_data(derive_key(root, address, 4)),
    )
    assert not np.array_equal(
        jr.key_data(derive_key(root, address, 3)),
        jr.key_data(derive_key(root, other_operation, 3)),
    )
