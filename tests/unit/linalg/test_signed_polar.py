#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for inversion-safe 2D/3D signed polar rotations and 3x3 cofactor."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.linalg import (
    cofactor3x3,
    polar_rotation3,
    signed_polar_rotation2,
    signed_polar_rotation3,
    SmallLinearSolvePlan,
)
from phydrax.typing import (
    as_array,
    as_host_array,
    Dim,
    HostInt8,
    HostInt16,
    HostUInt8,
    HostUInt16,
    HostUInt32,
    HostUInt64,
    Int8,
    Int16,
    UInt8,
    UInt16,
    UInt64,
)


class _SampleDim(Dim, minimum=1):
    """Test sample axis."""


@pytest.mark.strict_jax
def test_cofactor3x3_matches_inverse_transpose_and_handles_singular() -> None:
    frame = jnp.array(
        [[2.0, 0.3, -0.2], [0.1, 1.5, 0.4], [-0.5, 0.2, 1.8]],
        dtype=jnp.float64,
    )
    cof = cofactor3x3(frame)
    det = jnp.linalg.det(frame)
    expected = det * jnp.linalg.inv(frame).T
    np.testing.assert_allclose(
        np.asarray(cof), np.asarray(expected), rtol=1e-12, atol=1e-12
    )

    singular = jnp.array(
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.5, -1.0, 0.2]],
        dtype=jnp.float64,
    )
    cof_sing = cofactor3x3(singular)
    assert bool(jnp.all(jnp.isfinite(cof_sing)))
    # F^T cof(F) = det(F) I = 0
    np.testing.assert_allclose(
        np.asarray(singular.T @ cof_sing), np.zeros((3, 3), dtype=np.float64), atol=1e-12
    )


@pytest.mark.strict_jax
def test_signed_polar_rotation2_proper_and_inverted_with_ad() -> None:
    theta = jnp.asarray(0.7, dtype=jnp.float64)
    r_true = jnp.array(
        [[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]],
        dtype=jnp.float64,
    )
    stretch = jnp.array([[1.4, 0.1], [0.1, 0.8]], dtype=jnp.float64)
    proper_f = r_true @ stretch
    res_proper = signed_polar_rotation2(proper_f)
    assert bool(res_proper.successful)
    assert bool(res_proper.proper)
    np.testing.assert_allclose(
        np.asarray(res_proper.value), np.asarray(r_true), rtol=1e-12, atol=1e-12
    )

    inverted_f = r_true @ jnp.diag(jnp.array([1.5, -0.4], dtype=jnp.float64))
    res_inv = signed_polar_rotation2(inverted_f)
    assert bool(res_inv.successful)
    assert not bool(res_inv.proper)
    np.testing.assert_allclose(
        np.asarray(res_inv.value @ res_inv.value.T), np.eye(2), atol=1e-12
    )
    assert float(jnp.linalg.det(res_inv.value)) == pytest.approx(1.0, abs=1e-12)

    grad_inv = jax.grad(
        lambda m: jnp.sum(
            signed_polar_rotation2(m).value * jnp.array([[1.0, 2.0], [-0.5, 0.3]])
        )
    )(inverted_f)
    assert bool(jnp.all(jnp.isfinite(grad_inv)))


@pytest.mark.strict_jax
def test_signed_polar_rotation2_extreme_scale_overflow_and_underflow() -> None:
    # Overflow-regime float32 and float64 frames must return exact SO(2) identity.
    f_big_f32 = jnp.asarray(1.0e20, dtype=jnp.float32) * jnp.eye(2, dtype=jnp.float32)
    res_big_f32 = signed_polar_rotation2(f_big_f32)
    assert bool(res_big_f32.finite)
    assert bool(res_big_f32.successful)
    assert bool(res_big_f32.proper)
    np.testing.assert_allclose(
        np.asarray(res_big_f32.value), np.eye(2, dtype=np.float32), atol=1e-6
    )

    f_big_f64 = jnp.asarray(1.0e160, dtype=jnp.float64) * jnp.eye(2, dtype=jnp.float64)
    res_big_f64 = signed_polar_rotation2(f_big_f64)
    assert bool(res_big_f64.finite)
    assert bool(res_big_f64.successful)
    assert bool(res_big_f64.proper)
    np.testing.assert_allclose(
        np.asarray(res_big_f64.value), np.eye(2, dtype=np.float64), atol=1e-12
    )

    # Underflow-regime float32 frame where unscaled det(F) underflows to 0 must
    # still certify proper=True via scaled determinant and return exact R = I.
    f_tiny_f32 = jnp.asarray(1.0e-25, dtype=jnp.float32) * jnp.eye(2, dtype=jnp.float32)
    res_tiny_f32 = signed_polar_rotation2(f_tiny_f32)
    assert bool(res_tiny_f32.finite)
    assert bool(res_tiny_f32.successful)
    assert bool(res_tiny_f32.proper)
    np.testing.assert_allclose(
        np.asarray(res_tiny_f32.value), np.eye(2, dtype=np.float32), atol=1e-6
    )

    # Non-finite input must fail closed with NaN value and successful=False.
    f_nan = jnp.array([[jnp.nan, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    res_nan = signed_polar_rotation2(f_nan)
    assert not bool(res_nan.finite)
    assert not bool(res_nan.successful)
    assert not bool(res_nan.proper)
    assert bool(jnp.all(jnp.isnan(res_nan.value)))

    # Verify AD derivative on rotated frame matches finite differences after scaling.
    theta = 0.45
    r_true = jnp.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=jnp.float64,
    )
    frame = 1.0e3 * (r_true @ jnp.array([[1.3, 0.2], [0.2, 0.7]], dtype=jnp.float64))
    tangent = jnp.array([[0.3, -0.4], [0.5, 0.1]], dtype=jnp.float64)
    _, jvp_val = jax.jvp(lambda m: signed_polar_rotation2(m).value, (frame,), (tangent,))
    eps = 1e-5
    fd_val = (
        signed_polar_rotation2(frame + eps * tangent).value
        - signed_polar_rotation2(frame - eps * tangent).value
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        np.asarray(jvp_val), np.asarray(fd_val), rtol=1e-6, atol=1e-9
    )


@pytest.mark.strict_jax
def test_signed_polar_rotation3_proper_inverted_and_sylvester_ad() -> None:
    angle = 0.6
    r_true = jnp.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    proper_f = r_true @ jnp.array(
        [[1.3, 0.1, 0.0], [0.1, 1.1, 0.05], [0.0, 0.05, 0.9]], dtype=jnp.float64
    )
    res_proper = signed_polar_rotation3(proper_f)
    ref = polar_rotation3(proper_f)
    assert bool(res_proper.successful)
    assert bool(res_proper.proper)
    np.testing.assert_allclose(
        np.asarray(res_proper.value), np.asarray(ref.value), rtol=1e-12, atol=1e-12
    )

    # Inverted frame with repeated positive singular values (1.2, 1.2, -0.4):
    # sigma_i + sigma_j != 0 for all i != j, so Sylvester tangent is smooth!
    inverted_f = r_true @ jnp.diag(jnp.array([1.2, 1.2, -0.4], dtype=jnp.float64))
    res_inv = signed_polar_rotation3(inverted_f)
    assert bool(res_inv.successful)
    assert not bool(res_inv.proper)
    np.testing.assert_allclose(
        np.asarray(res_inv.value @ res_inv.value.T), np.eye(3), atol=1e-12
    )
    assert float(jnp.linalg.det(res_inv.value)) == pytest.approx(1.0, abs=1e-12)

    tangent = jnp.array(
        [[0.1, -0.2, 0.3], [0.25, 0.05, -0.15], [-0.1, 0.2, 0.4]], dtype=jnp.float64
    )
    _, jvp_out = jax.jvp(
        lambda m: signed_polar_rotation3(m).value, (inverted_f,), (tangent,)
    )
    eps = 1e-6
    fd = (
        signed_polar_rotation3(inverted_f + eps * tangent).value
        - signed_polar_rotation3(inverted_f - eps * tangent).value
    ) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(jvp_out), np.asarray(fd), rtol=1e-6, atol=1e-6)

    # Mixed vmap over proper and inverted frames must produce finite values and gradients.
    batch = jnp.stack((proper_f, inverted_f), axis=0)
    grad_batch = jax.grad(
        lambda b: jnp.sum(jax.vmap(lambda m: signed_polar_rotation3(m).value)(b))
    )(batch)
    assert bool(jnp.all(jnp.isfinite(grad_batch)))


def test_signed_polar_rotation_validation() -> None:
    with pytest.raises(ValueError, match="shape \\(3, 3\\)"):
        cofactor3x3(jnp.eye(2, dtype=jnp.float64))
    with pytest.raises(ValueError, match="shape \\(2, 2\\)"):
        signed_polar_rotation2(jnp.eye(3, dtype=jnp.float64))
    with pytest.raises(ValueError, match="three-dimensional"):
        signed_polar_rotation3(
            jnp.eye(3, dtype=jnp.float64), plan=SmallLinearSolvePlan(2)
        )


def test_extended_integer_typing_forms() -> None:
    assert (
        as_array(np.array([1, 2], dtype=np.uint8), UInt8[_SampleDim], "u8").dtype
        == jnp.uint8
    )
    assert (
        as_array(np.array([1, 2], dtype=np.uint16), UInt16[_SampleDim], "u16").dtype
        == jnp.uint16
    )
    assert (
        as_array(np.array([1, 2], dtype=np.uint64), UInt64[_SampleDim], "u64").dtype
        == jnp.uint64
    )
    assert (
        as_array(np.array([-1, 2], dtype=np.int8), Int8[_SampleDim], "i8").dtype
        == jnp.int8
    )
    assert (
        as_array(np.array([-1, 2], dtype=np.int16), Int16[_SampleDim], "i16").dtype
        == jnp.int16
    )
    assert (
        as_host_array(
            np.array([1, 2], dtype=np.uint8), HostUInt8[_SampleDim], "hu8"
        ).dtype
        == np.uint8
    )
    assert (
        as_host_array(
            np.array([1, 2], dtype=np.uint16), HostUInt16[_SampleDim], "hu16"
        ).dtype
        == np.uint16
    )
    assert (
        as_host_array(
            np.array([1, 2], dtype=np.uint32), HostUInt32[_SampleDim], "hu32"
        ).dtype
        == np.uint32
    )
    assert (
        as_host_array(
            np.array([1, 2], dtype=np.uint64), HostUInt64[_SampleDim], "hu64"
        ).dtype
        == np.uint64
    )
    assert (
        as_host_array(np.array([-1, 2], dtype=np.int8), HostInt8[_SampleDim], "hi8").dtype
        == np.int8
    )
    assert (
        as_host_array(
            np.array([-1, 2], dtype=np.int16), HostInt16[_SampleDim], "hi16"
        ).dtype
        == np.int16
    )
