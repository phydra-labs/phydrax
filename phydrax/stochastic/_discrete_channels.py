#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Differentiable discrete memoryless channels via Gumbel-Softmax and straight through."""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_finite_float
from ..typing import checked, Dim, Float, Identifier, PRNGKey


class _InputDim(Dim):
    """Discrete channel input alphabet size."""


class _OutputDim(Dim):
    """Discrete channel output alphabet size."""


def _binary_entropy_bits(prob: float, /) -> float:
    if prob <= 0.0 or prob >= 1.0:
        return 0.0
    return -(prob * math.log2(prob) + (1.0 - prob) * math.log2(1.0 - prob))


def _validate_probability(value: ArrayLike, name: str, /) -> Array:
    arr = jnp.asarray(value)
    if arr.dtype == jnp.dtype(jnp.bool_) or jnp.issubdtype(
        arr.dtype, jnp.complexfloating
    ):
        raise TypeError(f"{name} must be a real numeric probability.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64)
    zero = jnp.asarray(0.0, dtype=arr.dtype)
    one = jnp.asarray(1.0, dtype=arr.dtype)
    return eqx.error_if(
        arr,
        ~jnp.all(jnp.isfinite(arr)) | jnp.any(arr < zero) | jnp.any(arr > one),
        f"{name} must be finite and lie in [0, 1].",
    )


def _validate_simplex(values: Array, name: str, /) -> Array:
    one = jnp.asarray(1.0, dtype=values.dtype)
    tolerance = jnp.asarray(max(1.0e-6, jnp.finfo(values.dtype).eps), dtype=values.dtype)
    return eqx.error_if(
        values,
        jnp.any(jnp.abs(jnp.sum(values, axis=-1) - one) > tolerance),
        f"{name} must sum to one along the input alphabet axis.",
    )


def _sample_categorical_relaxed(
    key: PRNGKey,
    probs: Array,
    temperature: float,
    straight_through: bool,
    /,
) -> Array:
    """Sample a relaxed categorical vector, optionally with a hard forward value."""
    temp_val = positive_finite_float(temperature, "temperature")
    if not isinstance(straight_through, bool):
        raise TypeError("straight_through must be a bool.")
    dtype = probs.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    nonzero = probs > zero
    log_probs = jnp.where(
        nonzero,
        jnp.log(jnp.where(nonzero, probs, one)),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    uniform = jr.uniform(
        key, shape=probs.shape, minval=eps, maxval=one - eps, dtype=dtype
    )
    gumbel = -jnp.log(-jnp.log(uniform))
    scores = log_probs + gumbel
    temp = jnp.asarray(temp_val, dtype=dtype)
    temp = eqx.error_if(
        temp,
        ~jnp.isfinite(temp) | (temp <= zero),
        "temperature must be finite and strictly positive in the probability dtype.",
    )
    peak = jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True))
    soft = jax.nn.softmax((scores - peak) / temp, axis=-1)
    if straight_through:
        hard = jax.nn.one_hot(jnp.argmax(scores, axis=-1), probs.shape[-1], dtype=dtype)
        return hard + (soft - jax.lax.stop_gradient(soft))
    return soft


@final
class BinarySymmetricChannel(StrictModule, NonTrainableState):
    """Differentiable Binary Symmetric Channel (BSC) with crossover probability ``p``."""

    crossover_prob: Array
    temperature: float = eqx.field(static=True)
    straight_through: bool = eqx.field(static=True)
    channel_id: str = eqx.field(static=True)

    def __init__(
        self,
        crossover_prob: ArrayLike = 0.05,
        /,
        *,
        temperature: float = 0.5,
        straight_through: bool = True,
    ) -> None:
        p = _validate_probability(crossover_prob, "crossover_prob")
        if p.ndim != 0:
            raise ValueError("crossover_prob must be a scalar in [0, 1].")
        temp = positive_finite_float(temperature, "temperature")
        if not isinstance(straight_through, bool):
            raise TypeError("straight_through must be a bool.")
        self.crossover_prob = p
        self.temperature = temp
        self.straight_through = straight_through
        self.channel_id = canonical_fingerprint(
            {
                "kind": "binary-symmetric-channel",
                "temperature": temp,
                "straight_through": straight_through,
            }
        )

    @property
    def transition_matrix(self) -> Array:
        one = jnp.asarray(1.0, dtype=self.crossover_prob.dtype)
        p = self.crossover_prob
        return jnp.asarray([[one - p, p], [p, one - p]], dtype=p.dtype)

    @property
    def capacity_bits(self) -> float:
        return 1.0 - _binary_entropy_bits(float(self.crossover_prob))

    def output_probabilities(self, bits: ArrayLike, /) -> Array:
        """Return ``(P(Y=0|x), P(Y=1|x))`` along trailing axis for hard or soft bits."""
        x = _validate_probability(bits, "bits")
        dtype = jnp.result_type(x.dtype, self.crossover_prob.dtype)
        x_f = x.astype(dtype)
        p = self.crossover_prob.astype(dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        p1 = x_f * (one - p) + (one - x_f) * p
        return jnp.stack((one - p1, p1), axis=-1)

    @checked
    def sample(
        self,
        key: PRNGKey,
        bits: ArrayLike,
        /,
        *,
        temperature: float | None = None,
        straight_through: bool | None = None,
    ) -> Array:
        """Sample output bit ``Y ∈ [0, 1]`` with differentiable Gumbel-Softmax / STE."""
        probs = self.output_probabilities(bits)
        temp = self.temperature if temperature is None else temperature
        ste = self.straight_through if straight_through is None else straight_through
        drawn = _sample_categorical_relaxed(key, probs, temp, ste)
        return drawn[..., 1]


@final
class BinaryZChannel(StrictModule, NonTrainableState):
    """Differentiable asymmetric Binary Z-Channel (``1 -> 0`` with probability ``p``)."""

    error_prob: Array
    temperature: float = eqx.field(static=True)
    straight_through: bool = eqx.field(static=True)
    channel_id: str = eqx.field(static=True)

    def __init__(
        self,
        error_prob: ArrayLike = 0.1,
        /,
        *,
        temperature: float = 0.5,
        straight_through: bool = True,
    ) -> None:
        p = _validate_probability(error_prob, "error_prob")
        if p.ndim != 0:
            raise ValueError("error_prob must be a scalar in [0, 1].")
        temp = positive_finite_float(temperature, "temperature")
        if not isinstance(straight_through, bool):
            raise TypeError("straight_through must be a bool.")
        self.error_prob = p
        self.temperature = temp
        self.straight_through = straight_through
        self.channel_id = canonical_fingerprint(
            {
                "kind": "binary-z-channel",
                "temperature": temp,
                "straight_through": straight_through,
            }
        )

    @property
    def transition_matrix(self) -> Array:
        dtype = self.error_prob.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        p = self.error_prob
        return jnp.asarray([[one, zero], [p, one - p]], dtype=dtype)

    @property
    def capacity_bits(self) -> float:
        p = float(self.error_prob)
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        return math.log2(1.0 + (1.0 - p) * (p ** (p / (1.0 - p))))

    def output_probabilities(self, bits: ArrayLike, /) -> Array:
        """Return ``(P(Y=0|x), P(Y=1|x))`` along trailing axis."""
        x = _validate_probability(bits, "bits")
        dtype = jnp.result_type(x.dtype, self.error_prob.dtype)
        x_f = x.astype(dtype)
        p = self.error_prob.astype(dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        p1 = x_f * (one - p)
        return jnp.stack((one - p1, p1), axis=-1)

    @checked
    def sample(
        self,
        key: PRNGKey,
        bits: ArrayLike,
        /,
        *,
        temperature: float | None = None,
        straight_through: bool | None = None,
    ) -> Array:
        """Sample output bit ``Y ∈ [0, 1]`` with differentiable Gumbel-Softmax / STE."""
        probs = self.output_probabilities(bits)
        temp = self.temperature if temperature is None else temperature
        ste = self.straight_through if straight_through is None else straight_through
        drawn = _sample_categorical_relaxed(key, probs, temp, ste)
        return drawn[..., 1]


@final
class BinaryErasureChannel(StrictModule, NonTrainableState):
    """Differentiable Binary Erasure Channel (BEC) with output alphabet ``{0, 1, E}``."""

    erasure_prob: Array
    temperature: float = eqx.field(static=True)
    straight_through: bool = eqx.field(static=True)
    channel_id: str = eqx.field(static=True)

    def __init__(
        self,
        erasure_prob: ArrayLike = 0.1,
        /,
        *,
        temperature: float = 0.5,
        straight_through: bool = True,
    ) -> None:
        e = _validate_probability(erasure_prob, "erasure_prob")
        if e.ndim != 0:
            raise ValueError("erasure_prob must be a scalar in [0, 1].")
        temp = positive_finite_float(temperature, "temperature")
        if not isinstance(straight_through, bool):
            raise TypeError("straight_through must be a bool.")
        self.erasure_prob = e
        self.temperature = temp
        self.straight_through = straight_through
        self.channel_id = canonical_fingerprint(
            {
                "kind": "binary-erasure-channel",
                "temperature": temp,
                "straight_through": straight_through,
            }
        )

    @property
    def transition_matrix(self) -> Array:
        dtype = self.erasure_prob.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        zero = jnp.asarray(0.0, dtype=dtype)
        e = self.erasure_prob
        return jnp.asarray([[one - e, zero, e], [zero, one - e, e]], dtype=dtype)

    @property
    def capacity_bits(self) -> float:
        return 1.0 - float(self.erasure_prob)

    def output_probabilities(self, bits: ArrayLike, /) -> Array:
        """Return ``(P(Y=0|x), P(Y=1|x), P(Y=E|x))`` along trailing axis."""
        x = _validate_probability(bits, "bits")
        dtype = jnp.result_type(x.dtype, self.erasure_prob.dtype)
        x_f = x.astype(dtype)
        e = self.erasure_prob.astype(dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        keep = one - e
        p0 = (one - x_f) * keep
        p1 = x_f * keep
        pe = jnp.broadcast_to(e, x_f.shape)
        return jnp.stack((p0, p1, pe), axis=-1)

    @checked
    def sample(
        self,
        key: PRNGKey,
        bits: ArrayLike,
        /,
        *,
        temperature: float | None = None,
        straight_through: bool | None = None,
    ) -> Array:
        """Sample ``(..., 3)`` relaxed/one-hot outputs over ``{0, 1, erasure}``."""
        probs = self.output_probabilities(bits)
        temp = self.temperature if temperature is None else temperature
        ste = self.straight_through if straight_through is None else straight_through
        return _sample_categorical_relaxed(key, probs, temp, ste)


@final
class DiscreteMemorylessChannel(StrictModule, NonTrainableState):
    """General differentiable M-to-N Discrete Memoryless Channel (DMC)."""

    __strict_contract__ = True

    transition_matrix: Float[_InputDim, _OutputDim]
    temperature: float = eqx.field(static=True)
    straight_through: bool = eqx.field(static=True)
    channel_id: Identifier = eqx.field(static=True)

    def __init__(
        self,
        transition_matrix: ArrayLike,
        /,
        *,
        temperature: float = 0.5,
        straight_through: bool = True,
    ) -> None:
        raw = jnp.asarray(transition_matrix)
        if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 1:
            raise ValueError(
                "transition_matrix must be a nonempty 2D array (input_size, output_size)."
            )
        if raw.dtype == jnp.dtype(jnp.bool_) or jnp.issubdtype(
            raw.dtype, jnp.complexfloating
        ):
            raise TypeError("transition_matrix must contain real probabilities.")
        if not jnp.issubdtype(raw.dtype, jnp.floating):
            raw = raw.astype(jnp.float64)
        dtype = raw.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        tol = jnp.asarray(1.0e-6, dtype=dtype)
        row_sums = jnp.sum(raw, axis=-1)
        validated = eqx.error_if(
            raw,
            ~jnp.all(jnp.isfinite(raw))
            | jnp.any(raw < zero)
            | jnp.any(jnp.abs(row_sums - one) > tol),
            "transition_matrix must be finite, nonnegative, and row-stochastic.",
        )
        temp = positive_finite_float(temperature, "temperature")
        if not isinstance(straight_through, bool):
            raise TypeError("straight_through must be a bool.")
        self.transition_matrix = validated
        self.temperature = temp
        self.straight_through = straight_through
        self.channel_id = canonical_fingerprint(
            {
                "kind": "discrete-memoryless-channel",
                "shape": list(validated.shape),
                "temperature": temp,
                "straight_through": straight_through,
            }
        )

    def output_probabilities(self, inputs: ArrayLike, /) -> Array:
        """Compute ``P(Y | X)`` for either integer symbol indices or simplex vectors."""
        arr = jnp.asarray(inputs)
        m = self.transition_matrix.shape[0]
        if jnp.issubdtype(arr.dtype, jnp.integer):
            indices = eqx.error_if(
                arr,
                jnp.any((arr < 0) | (arr >= m)),
                "inputs indices must lie within the input alphabet.",
            )
            return self.transition_matrix[indices]
        if arr.ndim < 1 or arr.shape[-1] != m:
            raise ValueError(
                f"Floating inputs must end in input alphabet size {m}; got {arr.shape}."
            )
        probs = _validate_simplex(_validate_probability(arr, "inputs"), "inputs").astype(
            self.transition_matrix.dtype
        )
        return probs @ self.transition_matrix

    @checked
    def sample(
        self,
        key: PRNGKey,
        inputs: ArrayLike,
        /,
        *,
        temperature: float | None = None,
        straight_through: bool | None = None,
    ) -> Array:
        """Sample ``(..., output_size)`` relaxed or straight-through one-hot outputs."""
        probs = self.output_probabilities(inputs)
        temp = self.temperature if temperature is None else temperature
        ste = self.straight_through if straight_through is None else straight_through
        return _sample_categorical_relaxed(key, probs, temp, ste)

    def mutual_information_bits(self, input_distribution: ArrayLike, /) -> Array:
        """Compute exact mutual information ``I(X; Y)`` in bits for prior ``p(x)``."""
        px = _validate_probability(input_distribution, "input_distribution")
        if px.shape != (self.transition_matrix.shape[0],):
            raise ValueError(
                "input_distribution must be a 1D vector matching input alphabet."
            )
        px = _validate_simplex(px, "input_distribution").astype(
            self.transition_matrix.dtype
        )
        dtype = px.dtype
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        py = px @ self.transition_matrix
        joint = px[:, None] * self.transition_matrix
        log2_e = jnp.asarray(1.0 / math.log(2.0), dtype=dtype)
        h_y = -jnp.sum(py * jnp.log(jnp.maximum(py, tiny))) * log2_e
        h_y_given_x = (
            -jnp.sum(joint * jnp.log(jnp.maximum(self.transition_matrix, tiny))) * log2_e
        )
        return jnp.maximum(h_y - h_y_given_x, jnp.asarray(0.0, dtype=dtype))


__all__ = [
    "BinaryErasureChannel",
    "BinarySymmetricChannel",
    "BinaryZChannel",
    "DiscreteMemorylessChannel",
]
