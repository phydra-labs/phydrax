#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.typing as phx_typing
from phydrax.signal import DiscreteWaveletTransform, WaveletBoundary


_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "signal"
_REFERENCE_METADATA_PATH = _FIXTURE_DIR / "pywavelets_reference.json"
_REFERENCE_ARRAYS_PATH = _FIXTURE_DIR / "pywavelets_reference.npz"


def test_discrete_wavelet_transform_contracts() -> None:
    metadata = json.loads(_REFERENCE_METADATA_PATH.read_text(encoding="utf-8"))
    rtol = float(metadata["tolerances"]["rtol"])
    atol = float(metadata["tolerances"]["atol"])
    assert rtol == 1e-12
    assert atol == 1e-12

    with np.load(_REFERENCE_ARRAYS_PATH) as reference:
        for case in metadata["cases"]:
            case_index = int(case["index"])
            values = reference[f"case_{case_index}_input"]
            assert tuple(values.shape) == tuple(int(dim) for dim in case["shape"])
            axes = tuple(int(axis) for axis in case["axes"])
            levels = int(case["levels"])
            wavelet = tuple(str(name) for name in case["wavelet"])
            boundary = tuple(
                phx_typing.parse(mode, WaveletBoundary, "boundary")
                for mode in case["boundary"]
            )
            transform = DiscreteWaveletTransform(
                axes,
                levels=levels,
                wavelet=wavelet,
                boundary=boundary,
            )

            actual = transform.analysis(values)
            expected_scaling = reference[f"case_{case_index}_scaling"]
            assert np.allclose(actual.scaling, expected_scaling, rtol=rtol, atol=atol)

            expected_detail_levels = case["detail_keys"]
            assert len(actual.details) == len(expected_detail_levels)
            for level_index, (detail_level, expected_keys) in enumerate(
                zip(actual.details, expected_detail_levels, strict=True)
            ):
                seen_keys: list[str] = []
                for label, band in zip(
                    transform.detail_labels, detail_level, strict=True
                ):
                    key = "".join("ad"[value] for value in label)
                    seen_keys.append(key)
                    expected_band = reference[
                        f"case_{case_index}_level_{level_index}_{key}"
                    ]
                    assert np.allclose(band, expected_band, rtol=rtol, atol=atol)
                assert seen_keys == [str(key) for key in expected_keys]
            assert np.allclose(
                transform.synthesis(actual),
                values,
                rtol=5e-12,
                atol=5e-12,
            )
    transform = DiscreteWaveletTransform(
        (-2,), levels=3, wavelet="db2", boundary="periodization"
    )
    values = jnp.asarray(np.random.default_rng(77).normal(size=(4, 24, 3)))

    coefficients = eqx.filter_jit(lambda plan, field: plan.analysis(field))(
        transform, values
    )
    reconstructed = eqx.filter_jit(lambda plan, coeffs: plan.synthesis(coeffs))(
        transform, coefficients
    )
    mapped = jax.vmap(lambda field: transform.synthesis(transform.analysis(field)))(
        values
    )
    gradient = jax.grad(
        lambda field: jnp.sum(transform.synthesis(transform.analysis(field)) ** 2)
    )(values)

    assert jnp.allclose(reconstructed, values, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(mapped, values, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(gradient, 2.0 * values, rtol=1e-11, atol=1e-11)
    transform = DiscreteWaveletTransform(
        (-2,), levels=2, wavelet="db2", boundary="periodization"
    )
    short = jnp.arange(17.0).reshape(17, 1)
    long = jnp.arange(29.0).reshape(29, 1)

    short_coefficients = transform.analysis(short)
    long_coefficients = transform.analysis(long)

    assert transform.synthesis(short_coefficients).shape == short.shape
    assert transform.synthesis(long_coefficients).shape == long.shape
    assert short_coefficients.transform_fingerprint == transform.fingerprint
    assert long_coefficients.transform_fingerprint == transform.fingerprint

    incompatible = DiscreteWaveletTransform(
        (-2,), levels=2, wavelet="haar", boundary="periodization"
    )
    with pytest.raises(ValueError, match="different transform"):
        incompatible.synthesis(short_coefficients)
    with pytest.raises(ValueError, match="at least one axis"):
        DiscreteWaveletTransform((), levels=1)
    with pytest.raises(ValueError, match="unique"):
        DiscreteWaveletTransform((0, 0), levels=1)
    with pytest.raises(ValueError, match="positive"):
        DiscreteWaveletTransform((0,), levels=0)
    with pytest.raises(ValueError, match="one value per transformed axis"):
        DiscreteWaveletTransform((0, 1), levels=1, wavelet=("haar",))
    with pytest.raises(ValueError, match="boundary"):
        # ty: ignore[invalid-argument-type]
        DiscreteWaveletTransform((0,), levels=1, boundary="reflect")

    transform = DiscreteWaveletTransform((0,), levels=3)
    with pytest.raises(ValueError, match="Too many wavelet levels"):
        transform.analysis(jnp.ones((4,)))
    with pytest.raises(ValueError, match="invalid"):
        DiscreteWaveletTransform((2,), levels=1).analysis(jnp.ones((4, 4)))
