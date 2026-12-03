#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hilbert bundle spectral convolution layers, fiber codecs, and neural operators."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import assert_never, ClassVar, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core as jcore
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax import ein
from phydrax._differentiation import DerivativeRegularity
from phydrax._doc import DOC_KEY0
from phydrax._dtype_names import (
    canonical_dtype,
    complex_precision_dtype,
    inexact_result_type,
    join_precision_dtype,
    real_precision_dtype_name,
)
from phydrax._model import register_artifact_value
from phydrax._strict import StrictModule
from phydrax._trainable import (
    fixed_field,
    NonTrainableState,
    parameter_field,
    ParameterOwner,
)
from phydrax._validation import positive_integer
from phydrax.discretization._spectral import BasisTransformPlan, ModalTransformKind
from phydrax.exterior._coefficients import SheafNormalization
from phydrax.graph._cochain import GraphEdgeSemantics
from phydrax.graph._ir import GraphIR
from phydrax.graph._manifold_graph import manifold_heat_kernel_graph
from phydrax.graph._sheaf import (
    _canonical_graph_edge_features,
    SheafLaplacianOperator,
)
from phydrax.graph._transport import (
    AbstractEdgeTransport,
    ContinuousConnectionTransport,
    EdgeTransportContext,
)
from phydrax.linalg import (
    matrix_exponential_action,
    ShiftedLinearSystemFamily,
    solve_shifted,
)
from phydrax.nn._contracts import AFFINE, compose_regularity
from phydrax.nn._keys import EvalKey, fold_in_eval_key
from phydrax.nn._utils import _get_size, _identity
from phydrax.nn.activations import activation_regularity
from phydrax.nn.layers._linear import Linear
from phydrax.nn.operator.architectures.conditioning._function_frame import (
    FUNCTION_PROJECTION_REGULARIZED,
    FUNCTION_PROJECTION_SUCCESS,
    FunctionFrameReconstructor,
    FunctionFrameSource,
    FunctionProjectionPolicy,
    LearnedFunctionFrame,
)
from phydrax.nn.operator.data import (
    FunctionSamples,
    OperatorBatch,
    OperatorOutputSpec,
    OperatorPrediction,
    slice_operator_batch,
)
from phydrax.nn.operator.engine import AbstractOperatorModel
from phydrax.nn.operator.topology import (
    gather_operator_graph_entities,
    operator_graph_from_samples,
)
from phydrax.sparse import EdgeRelation, route_reduce
from phydrax.typing import Dim, Float, parse, PRNGKey


class NodeDim(Dim):
    """Graph or point-cloud node axis."""


class FiberDim(Dim):
    """Encoded fiber basis axis."""


class InChannelDim(Dim):
    """Input feature channel axis."""


class OutChannelDim(Dim):
    """Output feature channel axis."""


class OrderDim(Dim):
    """Spectral filter basis order axis."""


BundleFilterKind: TypeAlias = Literal["chebyshev", "rational", "heat", "monomial"]
BundleInitKind: TypeAlias = Literal["near_identity", "glorot"]


def _require_finite_float(value: object, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


def _require_positive_float(value: object, name: str, /) -> float:
    result = _require_finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be strictly positive; got {result}.")
    return result


def _require_valid_pole(value: object, name: str, /) -> complex:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, complex, np.integer, np.floating, np.complexfloating)
    ):
        raise TypeError(f"{name} entries must be real or complex numbers.")
    pole = complex(value)
    if not (math.isfinite(pole.real) and math.isfinite(pole.imag)):
        raise ValueError(f"{name} entries must be finite; got {value!r}.")
    if pole.imag == 0.0 and pole.real >= 0.0:
        raise ValueError(f"{name} entries must lie strictly off [0, +inf); got {pole!r}.")
    return pole


def _real_dtype_of(dtype: DTypeLike, /) -> np.dtype:
    resolved = canonical_dtype(dtype)
    if jnp.issubdtype(resolved, jnp.complexfloating):
        return jnp.empty((), dtype=resolved).real.dtype
    if jnp.issubdtype(resolved, jnp.floating):
        return resolved
    return inexact_result_type(resolved)


def _complex_dtype_of(real_dtype: DTypeLike, /) -> np.dtype:
    return canonical_dtype(complex_precision_dtype(real_dtype))


def _inexact_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.bool_ or not jnp.issubdtype(array.dtype, jnp.number):
        raise TypeError(f"{name} must have a numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(inexact_result_type(array.dtype))
    return array


def _real_float_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.bool_ or jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.number):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(inexact_result_type(array.dtype))
    return array


def _scale_by_real(scale: Array, values: Array, /) -> Array:
    out_dtype = canonical_dtype(join_precision_dtype(scale.dtype, values.dtype))
    real_dt = _real_dtype_of(out_dtype)
    scale_r = scale.astype(real_dt)
    if jnp.issubdtype(out_dtype, jnp.complexfloating):
        vals_c = values.astype(out_dtype)
        return jax.lax.complex(scale_r * vals_c.real, scale_r * vals_c.imag)
    return scale_r * values.astype(real_dt)


def _mix_channels(section: Array, weight: Array, /) -> Array:
    """Apply channel weight ``(F_in, F_out)`` to ``(N, d, F_in)``."""
    out_dtype = canonical_dtype(join_precision_dtype(section.dtype, weight.dtype))
    real_dt = _real_dtype_of(out_dtype)
    w_r = weight.astype(real_dt)
    if jnp.issubdtype(out_dtype, jnp.complexfloating):
        sec_c = section.astype(out_dtype)
        return jax.lax.complex(
            ein.contract("ndf,fg->ndg", sec_c.real, w_r),
            ein.contract("ndf,fg->ndg", sec_c.imag, w_r),
        )
    return ein.contract("ndf,fg->ndg", section.astype(real_dt), w_r)


def _relative_l2_residual(reference: Array, reconstructed: Array, /) -> Array:
    diff = reference - reconstructed
    real_dt = _real_dtype_of(diff.dtype)
    err_sq = jnp.sum(jnp.real(jnp.conj(diff) * diff)).astype(real_dt)
    ref_sq = jnp.sum(jnp.real(jnp.conj(reference) * reference)).astype(real_dt)
    zero = jnp.asarray(0.0, dtype=real_dt)
    eps = jnp.asarray(1e-12, dtype=real_dt)
    ref_norm = jnp.sqrt(jnp.maximum(ref_sq, zero))
    err_norm = jnp.sqrt(jnp.maximum(err_sq, zero))
    return jnp.where(ref_norm > zero, err_norm / jnp.maximum(ref_norm, eps), zero)


def _inverse_softplus(scales: Sequence[float], dtype: DTypeLike | None, /) -> Array:
    resolved_dt = (
        jnp.float64
        if dtype is None
        else canonical_dtype(real_precision_dtype_name(dtype))
    )
    values = [scale + math.log(-math.expm1(-scale)) for scale in scales]
    return jnp.asarray(values, dtype=resolved_dt)


def _validate_fiber_section_shape(
    values: Array,
    expected_fiber: int | None,
    name: str,
    /,
) -> None:
    if values.ndim < 3:
        raise ValueError(
            f"{name} must have shape (..., num_nodes, fiber_dim, channels); "
            f"got {values.shape!r}."
        )
    if values.shape[-2] < 1 or values.shape[-1] < 1:
        raise ValueError(
            f"{name} fiber and channel dimensions must be positive; got {values.shape!r}."
        )
    if expected_fiber is not None and values.shape[-2] != expected_fiber:
        raise ValueError(
            f"{name} fiber dimension ({values.shape[-2]}) must match expected "
            f"({expected_fiber})."
        )


def _validate_coordinate_grid(
    coords: ArrayLike | None,
    coord_dim: int,
    raw_dim: int | None,
    name: str,
    /,
) -> Array:
    if coords is None:
        if coord_dim != 1 or raw_dim is None:
            raise ValueError(
                f"{name} is required unless coord_dim == 1 and raw_dim is provided."
            )
        count = positive_integer(raw_dim, "raw_dim")
        return jnp.linspace(0.0, 1.0, count, dtype=jnp.float64)[:, None]
    arr = _real_float_array(coords, name)
    if arr.ndim == 1 and coord_dim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != coord_dim:
        raise ValueError(
            f"{name} must have shape (num_samples, {coord_dim}); got {arr.shape!r}."
        )
    if raw_dim is not None and arr.shape[0] != positive_integer(raw_dim, "raw_dim"):
        raise ValueError(
            f"{name} sample count ({arr.shape[0]}) disagrees with raw_dim ({raw_dim})."
        )
    return arr


def _combine_complex_action(
    real_part: Array,
    imag_part: Array,
    complex_dt: np.dtype,
    /,
) -> Array:
    if jnp.issubdtype(real_part.dtype, jnp.complexfloating) or jnp.issubdtype(
        imag_part.dtype, jnp.complexfloating
    ):
        unit = jnp.asarray(1j, dtype=complex_dt)
        return real_part.astype(complex_dt) + unit * imag_part.astype(complex_dt)
    real_dt = _real_dtype_of(complex_dt)
    return jax.lax.complex(real_part.astype(real_dt), imag_part.astype(real_dt))


def _apply_linear_preserving_complex(
    linear: Linear,
    x: Array,
    /,
    *,
    key: EvalKey = DOC_KEY0,
) -> Array:
    """Apply affine ``Linear`` preserving imaginary components for complex inputs."""
    if not jnp.iscomplexobj(x):
        return linear(x, key=key)
    real_part = linear(jnp.real(x), key=key)
    imag_part = linear(jnp.imag(x), key=key)
    if linear.bias is not None:
        out_shape = linear._out_value_shape
        bias_shape = (
            (1,) * (imag_part.ndim - len(out_shape)) + out_shape if out_shape else ()
        )
        imag_part = imag_part - linear.bias.astype(imag_part.dtype).reshape(bias_shape)
    return jax.lax.complex(real_part, imag_part)


def _apply_activation_preserving_complex(
    activation: Callable[[Array], Array],
    x: Array,
    /,
) -> Array:
    """Apply pointwise activation via split real/imaginary parts on complex arrays."""
    if activation is _identity or not jnp.iscomplexobj(x):
        return activation(x)
    real_out = activation(jnp.real(x))
    imag_out = activation(jnp.imag(x))
    out_real_dt = canonical_dtype(join_precision_dtype(real_out.dtype, imag_out.dtype))
    return jax.lax.complex(
        real_out.astype(out_real_dt),
        imag_out.astype(out_real_dt),
    )


def _pair_rational_poles(
    poles: tuple[complex, ...],
    /,
) -> tuple[tuple[complex, ...], tuple[tuple[int, int, Literal["real", "imag"]], ...]]:
    """Validate conjugate-pair closure of non-real poles and build real-basis layout."""
    neg_indices = [idx for idx, pole in enumerate(poles) if pole.imag < 0.0]
    used_neg: set[int] = set()
    solve_poles: list[complex] = []
    basis_entries: list[tuple[int, int, Literal["real", "imag"]]] = []
    for idx, pole in enumerate(poles):
        if pole.imag == 0.0:
            solve_idx = len(solve_poles)
            solve_poles.append(pole)
            basis_entries.append((solve_idx, idx, "real"))
        elif pole.imag > 0.0:
            match_idx = _find_conjugate_pole_index(poles, pole, neg_indices, used_neg)
            used_neg.add(match_idx)
            solve_idx = len(solve_poles)
            solve_poles.append(pole)
            basis_entries.append((solve_idx, idx, "real"))
            basis_entries.append((solve_idx, match_idx, "imag"))
    if len(used_neg) != len(neg_indices):
        unmatched = next(poles[idx] for idx in neg_indices if idx not in used_neg)
        raise ValueError(
            "Non-real rational_poles must appear in complex-conjugate pairs; "
            f"unmatched pole {unmatched!r}."
        )
    basis_entries.sort(key=lambda item: item[1])
    return tuple(solve_poles), tuple(basis_entries)


def _find_conjugate_pole_index(
    poles: tuple[complex, ...],
    pole: complex,
    neg_indices: list[int],
    used_neg: set[int],
    /,
) -> int:
    for cand in neg_indices:
        if cand in used_neg:
            continue
        other = poles[cand]
        if math.isclose(
            other.real, pole.real, rel_tol=1e-12, abs_tol=1e-12
        ) and math.isclose(other.imag, -pole.imag, rel_tol=1e-12, abs_tol=1e-12):
            return cand
    raise ValueError(
        "Non-real rational_poles must appear in complex-conjugate pairs; "
        f"unmatched pole {pole!r}."
    )


def _resolve_filter_order(
    kind: BundleFilterKind,
    order: int | None,
    num_scales: int,
    num_poles: int,
    /,
) -> int:
    match kind:
        case "chebyshev" | "monomial":
            return 3 if order is None else positive_integer(order, "order")
        case "heat":
            resolved = num_scales if order is None else positive_integer(order, "order")
            if resolved != num_scales:
                raise ValueError(
                    f"For kind='heat', order ({resolved}) must equal "
                    f"len(heat_scales) ({num_scales})."
                )
            return resolved
        case "rational":
            expected = 1 + num_poles
            resolved = expected if order is None else positive_integer(order, "order")
            if resolved != expected:
                raise ValueError(
                    f"For kind='rational', order ({resolved}) must equal "
                    f"1 + len(rational_poles) ({expected})."
                )
            return resolved
        case _:
            assert_never(kind)


@final
class BundleFilterSpec(StrictModule, NonTrainableState):
    """Static spectral filter specification for ``HilbertBundleConvLayer``."""

    kind: BundleFilterKind = eqx.field(static=True)
    order: int = eqx.field(static=True)
    spectral_bound: float = eqx.field(static=True)
    heat_scales: tuple[float, ...] = eqx.field(static=True)
    rational_poles: tuple[complex, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: BundleFilterKind = "chebyshev",
        order: int | None = None,
        spectral_bound: float = 2.0,
        heat_scales: Sequence[float] = (0.5, 1.0, 2.0),
        rational_poles: Sequence[complex] = (-1.0 + 0.0j, -2.0 + 0.0j),
    ) -> None:
        parsed_kind = parse(kind, BundleFilterKind, "kind")
        bound = _require_positive_float(spectral_bound, "spectral_bound")
        if isinstance(heat_scales, (str, bytes)) or not isinstance(heat_scales, Sequence):
            raise TypeError("heat_scales must be a nonempty sequence of positive floats.")
        scales = tuple(
            _require_positive_float(value, "heat_scales") for value in heat_scales
        )
        if not scales:
            raise ValueError("heat_scales must be nonempty.")
        if isinstance(rational_poles, (str, bytes)) or not isinstance(
            rational_poles, Sequence
        ):
            raise TypeError(
                "rational_poles must be a nonempty sequence of complex numbers."
            )
        poles = tuple(
            _require_valid_pole(value, "rational_poles") for value in rational_poles
        )
        if not poles:
            raise ValueError("rational_poles must be nonempty.")
        _pair_rational_poles(poles)
        resolved_order = _resolve_filter_order(
            parsed_kind, order, len(scales), len(poles)
        )

        self.kind = parsed_kind
        self.order = resolved_order
        self.spectral_bound = bound
        self.heat_scales = scales
        self.rational_poles = poles


class AbstractFiberCodec(StrictModule):
    """Fiber-wise encoder/decoder mapping sampled fiber payloads to finite bases."""

    @property
    def raw_fiber_dim(self) -> int | None:
        return None

    @property
    def encoded_fiber_dim(self) -> int | None:
        return None

    @property
    def out_raw_fiber_dim(self) -> int | None:
        return self.raw_fiber_dim

    @abstractmethod
    def encode(self, values: ArrayLike, /) -> tuple[Array, Array]:
        """Encode ``(..., N, raw_dim, C)`` into ``((..., N, d, C), residual)``."""
        raise NotImplementedError

    @abstractmethod
    def decode(self, coefficients: ArrayLike, /) -> Array:
        """Decode ``(..., N, d, C)`` into ``(..., N, out_raw_dim, C)``."""
        raise NotImplementedError


@final
class IdentityFiberCodec(AbstractFiberCodec, NonTrainableState):
    """Pass-through fiber codec returning inputs unchanged with zero residual."""

    def encode(self, values: ArrayLike, /) -> tuple[Array, Array]:
        array = _inexact_array(values, "values")
        _validate_fiber_section_shape(array, None, "values")
        zero = jnp.asarray(0.0, dtype=_real_dtype_of(array.dtype))
        return array, zero

    def decode(self, coefficients: ArrayLike, /) -> Array:
        array = _inexact_array(coefficients, "coefficients")
        _validate_fiber_section_shape(array, None, "coefficients")
        return array


@final
class FourierFiberCodec(AbstractFiberCodec, NonTrainableState):
    """Truncated real Fourier fiber codec backed by orthonormal ``rfft``/``irfft``."""

    num_modes: int = eqx.field(static=True)
    signal_length: int = eqx.field(static=True)

    def __init__(self, num_modes: int, signal_length: int, /) -> None:
        modes = positive_integer(num_modes, "num_modes")
        length = positive_integer(signal_length, "signal_length")
        if length < 2 * modes:
            raise ValueError(
                f"signal_length ({length}) must be at least 2 * num_modes ({2 * modes})."
            )
        self.num_modes = modes
        self.signal_length = length

    @property
    def raw_fiber_dim(self) -> int:
        return self.signal_length

    @property
    def encoded_fiber_dim(self) -> int:
        return 2 * self.num_modes + 1

    @property
    def out_raw_fiber_dim(self) -> int:
        return self.signal_length

    def _harmonic_weights(self, dtype: np.dtype, /) -> Array:
        sqrt_two = jnp.sqrt(jnp.asarray(2.0, dtype=dtype))
        weights = jnp.full((self.num_modes,), sqrt_two, dtype=dtype)
        if self.signal_length == 2 * self.num_modes:
            weights = weights.at[-1].set(jnp.asarray(1.0, dtype=dtype))
        return weights

    def encode(self, values: ArrayLike, /) -> tuple[Array, Array]:
        array = _real_float_array(values, "values")
        _validate_fiber_section_shape(array, self.signal_length, "values")
        spec = jnp.fft.rfft(array, axis=-2, norm="ortho")
        real_dt = array.dtype
        weights = self._harmonic_weights(real_dt)
        w_shape = (1,) * (array.ndim - 2) + (self.num_modes, 1)
        w_b = weights.reshape(w_shape)
        dc = spec[..., 0:1, :].real.astype(real_dt)
        harmonics = spec[..., 1 : 1 + self.num_modes, :]
        re_part = harmonics.real.astype(real_dt) * w_b
        im_part = harmonics.imag.astype(real_dt) * w_b
        if self.signal_length == 2 * self.num_modes:
            im_part = im_part.at[..., -1:, :].set(jnp.asarray(0.0, dtype=real_dt))
        encoded = jnp.concatenate((dc, re_part, im_part), axis=-2)
        reconstructed = self.decode(encoded)
        residual = _relative_l2_residual(array, reconstructed)
        return encoded, residual

    def decode(self, coefficients: ArrayLike, /) -> Array:
        coeffs = _real_float_array(coefficients, "coefficients")
        _validate_fiber_section_shape(coeffs, self.encoded_fiber_dim, "coefficients")
        real_dt = coeffs.dtype
        weights = self._harmonic_weights(real_dt)
        w_shape = (1,) * (coeffs.ndim - 2) + (self.num_modes, 1)
        inv_w = jnp.asarray(1.0, dtype=real_dt) / weights.reshape(w_shape)
        dc = jax.lax.complex(coeffs[..., 0:1, :], jnp.zeros_like(coeffs[..., 0:1, :]))
        re_part = coeffs[..., 1 : 1 + self.num_modes, :] * inv_w
        im_part = coeffs[..., 1 + self.num_modes : 1 + 2 * self.num_modes, :] * inv_w
        if self.signal_length == 2 * self.num_modes:
            im_part = im_part.at[..., -1:, :].set(jnp.asarray(0.0, dtype=real_dt))
        harmonics = jax.lax.complex(re_part, im_part)
        kept = jnp.concatenate((dc, harmonics), axis=-2)
        total_rfft = self.signal_length // 2 + 1
        pad_count = total_rfft - (self.num_modes + 1)
        if pad_count > 0:
            pad_shape = coeffs.shape[:-2] + (pad_count, coeffs.shape[-1])
            spec = jnp.concatenate(
                (kept, jnp.zeros(pad_shape, dtype=kept.dtype)), axis=-2
            )
        else:
            spec = kept
        return jnp.fft.irfft(
            spec,
            n=self.signal_length,
            axis=-2,
            norm="ortho",
        ).astype(real_dt)


@final
class BasisTransformFiberCodec(AbstractFiberCodec, NonTrainableState):
    """Fiber codec wrapping a 1D ``phydrax.discretization.BasisTransformPlan``."""

    analysis: Array = fixed_field()
    synthesis: Array = fixed_field()
    basis: ModalTransformKind = eqx.field(static=True)
    sample_size: int = eqx.field(static=True)
    num_modes: int = eqx.field(static=True)
    plan_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        plan: BasisTransformPlan,
        /,
        *,
        num_modes: int | None = None,
    ) -> None:
        if not isinstance(plan, BasisTransformPlan):
            raise TypeError("plan must be a BasisTransformPlan.")
        if len(plan.sample_shape) != 1:
            raise ValueError(
                "BasisTransformFiberCodec requires a 1D BasisTransformPlan; "
                f"got sample_shape={plan.sample_shape!r}."
            )
        sample_size = plan.sample_shape[0]
        max_modes = plan.n_modes[0]
        modes = (
            max_modes if num_modes is None else positive_integer(num_modes, "num_modes")
        )
        if modes > max_modes:
            raise ValueError(
                f"num_modes ({modes}) cannot exceed plan mode count ({max_modes})."
            )
        self.analysis = jnp.asarray(plan.analysis_matrices[0][:modes, :])
        self.synthesis = jnp.asarray(plan.synthesis_matrices[0][:, :modes])
        self.basis = plan.bases[0]
        self.sample_size = sample_size
        self.num_modes = modes
        self.plan_fingerprint = plan.fingerprint

    @property
    def raw_fiber_dim(self) -> int:
        return self.sample_size

    @property
    def encoded_fiber_dim(self) -> int:
        return self.num_modes

    @property
    def out_raw_fiber_dim(self) -> int:
        return self.sample_size

    def encode(self, values: ArrayLike, /) -> tuple[Array, Array]:
        array = _inexact_array(values, "values")
        _validate_fiber_section_shape(array, self.sample_size, "values")
        out_dtype = canonical_dtype(
            join_precision_dtype(array.dtype, self.analysis.dtype)
        )
        real_dt = _real_dtype_of(out_dtype)
        analysis = self.analysis.astype(real_dt)
        if jnp.issubdtype(out_dtype, jnp.complexfloating):
            arr_c = array.astype(out_dtype)
            coeffs = jax.lax.complex(
                ein.contract("ml,...lc->...mc", analysis, arr_c.real),
                ein.contract("ml,...lc->...mc", analysis, arr_c.imag),
            )
        else:
            coeffs = ein.contract("ml,...lc->...mc", analysis, array.astype(real_dt))
        reconstructed = self.decode(coeffs)
        residual = _relative_l2_residual(array.astype(out_dtype), reconstructed)
        return coeffs, residual

    def decode(self, coefficients: ArrayLike, /) -> Array:
        coeffs = _inexact_array(coefficients, "coefficients")
        _validate_fiber_section_shape(coeffs, self.num_modes, "coefficients")
        out_dtype = canonical_dtype(
            join_precision_dtype(coeffs.dtype, self.synthesis.dtype)
        )
        real_dt = _real_dtype_of(out_dtype)
        synthesis = self.synthesis.astype(real_dt)
        if jnp.issubdtype(out_dtype, jnp.complexfloating):
            coeffs_c = coeffs.astype(out_dtype)
            return jax.lax.complex(
                ein.contract("lm,...mc->...lc", synthesis, coeffs_c.real),
                ein.contract("lm,...mc->...lc", synthesis, coeffs_c.imag),
            )
        return ein.contract("lm,...mc->...lc", synthesis, coeffs.astype(real_dt))


def _resolve_function_frame_owner(
    frame: LearnedFunctionFrame | FunctionFrameReconstructor,
    projection_policy: FunctionProjectionPolicy | None,
    /,
) -> tuple[
    LearnedFunctionFrame | FunctionFrameReconstructor,
    FunctionProjectionPolicy,
    int,
    int,
    int,
]:
    if projection_policy is not None and not isinstance(
        projection_policy, FunctionProjectionPolicy
    ):
        raise TypeError("projection_policy must be a FunctionProjectionPolicy or None.")

    if isinstance(frame, FunctionFrameReconstructor):
        if len(frame.sources) != 1:
            raise ValueError(
                "FunctionFrameFiberCodec requires a single-source "
                "FunctionFrameReconstructor."
            )
        source0 = frame.sources[0]
        if source0.frame.channels != 1 or _get_size(frame.out_size) != 1:
            raise ValueError(
                "FunctionFrameFiberCodec requires scalar-channel function frames."
            )
        policy = (
            source0.projection_policy if projection_policy is None else projection_policy
        )
        bound_frame: LearnedFunctionFrame | FunctionFrameReconstructor = frame
        if projection_policy is not None:
            bound_frame = FunctionFrameReconstructor(
                sources=(
                    FunctionFrameSource(
                        source0.name,
                        source0.frame,
                        projection_policy=policy,
                        coefficient_map=source0.coefficient_map,
                    ),
                ),
                target_frame=frame.target_frame,
                fusion=frame.operator.fusion,
                branch_mixer=frame.operator.branch_mixer,
            )
        return (
            bound_frame,
            policy,
            source0.frame.coord_dim,
            frame.coord_dim,
            frame.latent_size,
        )

    if isinstance(frame, LearnedFunctionFrame):
        if frame.channels != 1:
            raise ValueError(
                "FunctionFrameFiberCodec requires a scalar-channel LearnedFunctionFrame."
            )
        policy = (
            FunctionProjectionPolicy(ridge=1e-6, rank_policy="regularized")
            if projection_policy is None
            else projection_policy
        )
        return frame, policy, frame.coord_dim, frame.coord_dim, frame.rank

    raise TypeError("frame must be a LearnedFunctionFrame or FunctionFrameReconstructor.")


def _resolve_function_frame_grids(
    fiber_coordinates: ArrayLike | None,
    decode_coordinates: ArrayLike | None,
    quadrature_weights: ArrayLike | None,
    in_coord_dim: int,
    out_coord_dim: int,
    raw_dim: int | None,
    /,
) -> tuple[Array, Array | None, Array | None, int]:
    in_coords = _validate_coordinate_grid(
        fiber_coordinates, in_coord_dim, raw_dim, "fiber_coordinates"
    )
    if decode_coordinates is None:
        if in_coord_dim != out_coord_dim:
            raise ValueError(
                "decode_coordinates is required when source and target coordinate "
                "dimensions differ."
            )
        dec_coords: Array | None = None
        out_raw_dim = in_coords.shape[0]
    else:
        dec_coords = _validate_coordinate_grid(
            decode_coordinates, out_coord_dim, None, "decode_coordinates"
        )
        out_raw_dim = dec_coords.shape[0]

    if quadrature_weights is None:
        quad_arr: Array | None = None
    else:
        quad_arr = _real_float_array(quadrature_weights, "quadrature_weights")
        if quad_arr.shape != (in_coords.shape[0],):
            raise ValueError(
                f"quadrature_weights must have shape ({in_coords.shape[0]},); "
                f"got {quad_arr.shape!r}."
            )
    return in_coords, dec_coords, quad_arr, out_raw_dim


@final
class FunctionFrameFiberCodec(AbstractFiberCodec):
    """Fiber codec backed by a ``LearnedFunctionFrame`` or ``FunctionFrameReconstructor``."""

    frame: LearnedFunctionFrame | FunctionFrameReconstructor
    fiber_coordinates: Array = fixed_field()
    decode_coordinates: Array | None = fixed_field()
    quadrature_weights: Array | None = fixed_field()
    projection_policy: FunctionProjectionPolicy
    raw_dim: int = eqx.field(static=True)
    out_raw_dim: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)

    def __init__(
        self,
        frame: LearnedFunctionFrame | FunctionFrameReconstructor,
        /,
        *,
        fiber_coordinates: ArrayLike | None = None,
        decode_coordinates: ArrayLike | None = None,
        quadrature_weights: ArrayLike | None = None,
        projection_policy: FunctionProjectionPolicy | None = None,
        raw_dim: int | None = None,
    ) -> None:
        bound_frame, policy, in_coord_dim, out_coord_dim, rank = (
            _resolve_function_frame_owner(frame, projection_policy)
        )
        in_coords, dec_coords, quad_arr, out_raw_dim = _resolve_function_frame_grids(
            fiber_coordinates,
            decode_coordinates,
            quadrature_weights,
            in_coord_dim,
            out_coord_dim,
            raw_dim,
        )

        self.frame = bound_frame
        self.fiber_coordinates = in_coords
        self.decode_coordinates = dec_coords
        self.quadrature_weights = quad_arr
        self.projection_policy = policy
        self.raw_dim = in_coords.shape[0]
        self.out_raw_dim = out_raw_dim
        self.rank = rank

    @property
    def raw_fiber_dim(self) -> int:
        return self.raw_dim

    @property
    def encoded_fiber_dim(self) -> int:
        return self.rank

    @property
    def out_raw_fiber_dim(self) -> int:
        return self.out_raw_dim

    def encode(self, values: ArrayLike, /) -> tuple[Array, Array]:
        array = _real_float_array(values, "values")
        _validate_fiber_section_shape(array, self.raw_dim, "values")
        lead_shape = array.shape[:-2]
        channels = array.shape[-1]
        total_cases = math.prod(lead_shape) * channels
        flat_vals = jnp.swapaxes(array, -2, -1).reshape((total_cases, self.raw_dim))
        samples = FunctionSamples(
            values=flat_vals,
            coordinates=self.fiber_coordinates,
            quadrature_weights=self.quadrature_weights,
        )
        if isinstance(self.frame, LearnedFunctionFrame):
            report = self.frame.project(
                samples,
                case_shape=(total_cases,),
                policy=self.projection_policy,
            )
            coeffs_flat = report.coefficients
        else:
            source_name = self.frame.sources[0].name
            query_coords = (
                self.fiber_coordinates
                if self.decode_coordinates is None
                else self.decode_coordinates
            )
            batch = OperatorBatch(
                inputs={source_name: samples},
                queries={"query": FunctionSamples(values=None, coordinates=query_coords)},
                case_axes=("case",),
            )
            encoding = self.frame.encode_inputs(batch)
            report = encoding.reports[source_name]
            coeffs_flat = encoding.fused_coefficients

        projection_failed = jnp.any(~report.valid) | jnp.any(
            (report.status != FUNCTION_PROJECTION_SUCCESS)
            & (report.status != FUNCTION_PROJECTION_REGULARIZED)
        )
        coeffs_flat = eqx.error_if(
            coeffs_flat,
            projection_failed,
            "FunctionFrameFiberCodec projection failed.",
        )

        coeffs = jnp.swapaxes(
            coeffs_flat.reshape((*lead_shape, channels, self.rank)), -2, -1
        ).astype(array.dtype)
        res_sum = jnp.sum(report.residual_energy)
        tgt_sum = jnp.sum(report.target_energy)
        zero = jnp.asarray(0.0, dtype=res_sum.dtype)
        one = jnp.asarray(1.0, dtype=res_sum.dtype)
        residual = jnp.where(
            tgt_sum > zero,
            jnp.sqrt(
                jnp.maximum(res_sum, zero) / jnp.where(tgt_sum > zero, tgt_sum, one)
            ),
            zero,
        ).astype(array.dtype)
        return coeffs, residual

    def decode(self, coefficients: ArrayLike, /) -> Array:
        coeffs = _real_float_array(coefficients, "coefficients")
        _validate_fiber_section_shape(coeffs, self.rank, "coefficients")
        lead_shape = coeffs.shape[:-2]
        channels = coeffs.shape[-1]
        total_cases = math.prod(lead_shape) * channels
        flat_coeffs = jnp.swapaxes(coeffs, -2, -1).reshape((total_cases, self.rank))
        dec_coords = (
            self.fiber_coordinates
            if self.decode_coordinates is None
            else self.decode_coordinates
        )
        query = FunctionSamples(values=None, coordinates=dec_coords)
        target_frame = (
            self.frame.target_frame
            if isinstance(self.frame, FunctionFrameReconstructor)
            else self.frame
        )
        decoded = target_frame.decode(flat_coeffs, query, case_shape=(total_cases,))
        if decoded.ndim == 3 and decoded.shape[-1] == 1:
            decoded = decoded[..., 0]
        return jnp.swapaxes(
            decoded.reshape((*lead_shape, channels, self.out_raw_dim)), -2, -1
        ).astype(coeffs.dtype)


def _init_filter_weights(
    order: int,
    in_channels: int,
    out_channels: int,
    init_mode: BundleInitKind,
    dtype: DTypeLike | None,
    key: PRNGKey,
    /,
) -> Array:
    param_dtype = (
        jnp.float64
        if dtype is None
        else canonical_dtype(real_precision_dtype_name(dtype))
    )
    glorot_scale = jnp.asarray(
        math.sqrt(2.0 / (in_channels + out_channels)), dtype=param_dtype
    )
    match init_mode:
        case "glorot":
            return (
                jr.normal(key, (order, in_channels, out_channels), dtype=param_dtype)
                * glorot_scale
            )
        case "near_identity":
            k0, k1 = jr.split(key, 2)
            w0 = (
                jr.normal(k0, (1, in_channels, out_channels), dtype=param_dtype)
                * glorot_scale
            )
            if order == 1:
                return w0
            small = jnp.asarray(1e-2, dtype=param_dtype)
            w_rest = (
                jr.normal(k1, (order - 1, in_channels, out_channels), dtype=param_dtype)
                * small
            )
            return jnp.concatenate((w0, w_rest), axis=0)
        case _:
            assert_never(init_mode)


def _apply_modal_filter(
    section: Array,
    operator: SheafLaplacianOperator,
    weight: Array,
    filter_spec: BundleFilterSpec,
    /,
) -> Array:
    """Evaluate Chebyshev or monomial sheaf filter with one rfft/irfft round-trip."""
    fiber_dim = section.shape[1]
    real_dt = _real_dtype_of(
        canonical_dtype(
            join_precision_dtype(section.dtype, weight.dtype, operator.target.dtype)
        )
    )
    modal_x = jnp.fft.rfft(section.astype(real_dt), axis=-2)
    w_r = weight.astype(real_dt)

    def mix_modal(term: Array, w_k: Array) -> Array:
        return jax.lax.complex(
            ein.contract("nmf,fg->nmg", term.real, w_k),
            ein.contract("nmf,fg->nmg", term.imag, w_k),
        )

    order = filter_spec.order
    match filter_spec.kind:
        case "chebyshev":
            scale = jnp.asarray(2.0 / filter_spec.spectral_bound, dtype=real_dt)
            two = jnp.asarray(2.0, dtype=real_dt)

            def rescaled(u: Array) -> Array:
                return _scale_by_real(scale, operator.apply_modal_section(u)) - u

            t0 = modal_x
            acc = mix_modal(t0, w_r[0])
            if order >= 2:
                t1 = rescaled(t0)
                acc = acc + mix_modal(t1, w_r[1])
                for index in range(2, order):
                    t_next = _scale_by_real(two, rescaled(t1)) - t0
                    acc = acc + mix_modal(t_next, w_r[index])
                    t0, t1 = t1, t_next
        case "monomial":
            current = modal_x
            acc = mix_modal(current, w_r[0])
            for index in range(1, order):
                current = operator.apply_modal_section(current)
                acc = acc + mix_modal(current, w_r[index])
        case "heat" | "rational":
            raise ValueError(
                f"Modal fast path does not apply to filter kind {filter_spec.kind!r}."
            )
        case _:
            assert_never(filter_spec.kind)

    return jnp.fft.irfft(acc, n=fiber_dim, axis=-2).astype(real_dt)


def _apply_chebyshev_general(
    section: Array,
    operator: SheafLaplacianOperator,
    weight: Array,
    filter_spec: BundleFilterSpec,
    real_dt: np.dtype,
    /,
) -> Array:
    scale = jnp.asarray(2.0 / filter_spec.spectral_bound, dtype=real_dt)
    two = jnp.asarray(2.0, dtype=real_dt)

    def rescaled(u: Array) -> Array:
        return _scale_by_real(scale, operator.apply_section(u)) - u

    t0 = section
    acc = _mix_channels(t0, weight[0])
    if filter_spec.order >= 2:
        t1 = rescaled(t0)
        acc = acc + _mix_channels(t1, weight[1])
        for index in range(2, filter_spec.order):
            t_next = _scale_by_real(two, rescaled(t1)) - t0
            acc = acc + _mix_channels(t_next, weight[index])
            t0, t1 = t1, t_next
    return acc


def _apply_monomial_general(
    section: Array,
    operator: SheafLaplacianOperator,
    weight: Array,
    order: int,
    /,
) -> Array:
    current = section
    acc = _mix_channels(current, weight[0])
    for index in range(1, order):
        current = operator.apply_section(current)
        acc = acc + _mix_channels(current, weight[index])
    return acc


def _heat_diffusion_basis(
    source_section: Array,
    operator: SheafLaplacianOperator,
    scales: Array,
    /,
) -> tuple[Array, Array]:
    """Evaluate ``exp(-t_k L) x`` across all scales and channels with success status."""
    outputs: list[Array] = []
    statuses: list[Array] = []
    for index in range(scales.shape[0]):
        neg_scale = -scales[index]

        def heat_channel(
            channel_slice: Array,
            scale_val: Array = neg_scale,
        ) -> tuple[Array, Array]:
            result = matrix_exponential_action(operator, channel_slice, scale_val)
            return result.value, jnp.all(result.successful)

        diffused, ok = jax.vmap(heat_channel, in_axes=-1, out_axes=(-1, 0))(
            source_section
        )
        outputs.append(diffused)
        statuses.append(jnp.all(ok))
    return jnp.stack(outputs, axis=0), jnp.all(jnp.stack(statuses))


def _apply_heat_general(
    section: Array,
    operator: SheafLaplacianOperator,
    weight: Array,
    heat_log_scales: Array,
    real_dt: np.dtype,
    /,
) -> Array:
    scales = jax.nn.softplus(heat_log_scales).astype(real_dt)
    if scales.shape[0] < 1:
        raise ValueError("Heat filter requires at least one positive scale.")
    if jnp.issubdtype(section.dtype, jnp.complexfloating) and not jnp.issubdtype(
        operator.source.dtype, jnp.complexfloating
    ):
        real_basis, real_ok = _heat_diffusion_basis(
            jnp.real(section).astype(operator.source.dtype), operator, scales
        )
        imag_basis, imag_ok = _heat_diffusion_basis(
            jnp.imag(section).astype(operator.source.dtype), operator, scales
        )
        basis = jax.lax.complex(real_basis, imag_basis)
        all_successful = real_ok & imag_ok
    else:
        basis, all_successful = _heat_diffusion_basis(
            section.astype(operator.source.dtype), operator, scales
        )
    acc = _mix_channels(basis[0], weight[0])
    for index in range(1, scales.shape[0]):
        acc = acc + _mix_channels(basis[index], weight[index])
    return eqx.error_if(
        acc,
        ~all_successful,
        "HilbertBundleConvLayer heat filter action failed.",
    )


def _shifted_resolvent_basis(
    source_section: Array,
    operator: SheafLaplacianOperator,
    shifts: Array,
    /,
) -> tuple[Array, Array]:
    """Solve ``(p_j I - L) y_j = x`` for all shifts with one Krylov build per channel."""
    family = ShiftedLinearSystemFamily(operator, shifts)

    def solve_channel(channel_slice: Array) -> tuple[Array, Array]:
        result = solve_shifted(family, channel_slice)
        return result.value, result.all_successful

    solutions, ok = jax.vmap(solve_channel, in_axes=-1, out_axes=(-1, 0))(source_section)
    return solutions, jnp.all(ok)


def _pole_shift_array(
    poles: tuple[complex, ...],
    real_dt: np.dtype,
    complex_dt: np.dtype,
    /,
) -> Array:
    with jax.ensure_compile_time_eval():
        if any(pole.imag != 0.0 for pole in poles):
            return jnp.asarray(poles, dtype=complex_dt)
        return jnp.asarray([pole.real for pole in poles], dtype=real_dt)


def _apply_rational_general(
    section: Array,
    operator: SheafLaplacianOperator,
    weight: Array,
    poles: tuple[complex, ...],
    real_dt: np.dtype,
    keep_complex: bool,
    /,
) -> Array:
    complex_dt = _complex_dtype_of(real_dt)
    acc = _mix_channels(section, weight[0])
    if not keep_complex:
        solve_poles, basis_entries = _pair_rational_poles(poles)
        shifts = _pole_shift_array(solve_poles, real_dt, complex_dt)
        solutions, all_successful = _shifted_resolvent_basis(
            section.astype(operator.source.dtype), operator, shifts
        )
        for solve_idx, pole_idx, part in basis_entries:
            basis = (
                jnp.real(solutions[solve_idx]).astype(real_dt)
                if part == "real"
                else jnp.imag(solutions[solve_idx]).astype(real_dt)
            )
            acc = acc + _mix_channels(basis, weight[pole_idx + 1])
        return eqx.error_if(
            acc,
            ~all_successful,
            "HilbertBundleConvLayer rational filter action failed.",
        )

    shifts = _pole_shift_array(poles, real_dt, complex_dt)
    if jnp.issubdtype(section.dtype, jnp.complexfloating) and not jnp.issubdtype(
        operator.source.dtype, jnp.complexfloating
    ):
        sol_real, ok_real = _shifted_resolvent_basis(
            jnp.real(section).astype(operator.source.dtype), operator, shifts
        )
        sol_imag, ok_imag = _shifted_resolvent_basis(
            jnp.imag(section).astype(operator.source.dtype), operator, shifts
        )
        solutions = _combine_complex_action(sol_real, sol_imag, complex_dt)
        all_successful = ok_real & ok_imag
    else:
        solutions, all_successful = _shifted_resolvent_basis(
            section.astype(operator.source.dtype), operator, shifts
        )
    for index in range(len(poles)):
        acc = acc + _mix_channels(solutions[index], weight[index + 1])
    return eqx.error_if(
        acc,
        ~all_successful,
        "HilbertBundleConvLayer rational filter action failed.",
    )


@final
class HilbertBundleConvLayer(StrictModule, ParameterOwner):
    """Spectral convolution layer acting on sections of a sheaf / Hilbert bundle."""

    __strict_contract__ = True

    weight: Float[OrderDim, InChannelDim, OutChannelDim] = parameter_field()
    bias: Float[OutChannelDim] = parameter_field()
    skip: Linear | None
    heat_log_scales: Float[OrderDim] | None = parameter_field()
    filter_spec: BundleFilterSpec = eqx.field(static=True)
    activation: Callable[[Array], Array]
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    residual: bool = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        /,
        *,
        filter_spec: BundleFilterSpec | None = None,
        activation: Callable[[Array], Array] | None = jax.nn.gelu,
        residual: bool = True,
        init_mode: BundleInitKind = "near_identity",
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        in_ch = positive_integer(in_channels, "in_channels")
        out_ch = positive_integer(out_channels, "out_channels")
        spec = BundleFilterSpec() if filter_spec is None else filter_spec
        if not isinstance(spec, BundleFilterSpec):
            raise TypeError("filter_spec must be a BundleFilterSpec or None.")
        parsed_init = parse(init_mode, BundleInitKind, "init_mode")
        parsed_key = parse(key, PRNGKey, "key")
        if activation is not None and not callable(activation):
            raise TypeError("activation must be callable or None.")
        act: Callable[[Array], Array] = _identity if activation is None else activation
        if not isinstance(residual, bool):
            raise TypeError("residual must be a bool.")

        param_dtype = (
            jnp.float64
            if dtype is None
            else canonical_dtype(real_precision_dtype_name(dtype))
        )
        w_key, s_key = jr.split(parsed_key, 2)
        weight = _init_filter_weights(
            spec.order, in_ch, out_ch, parsed_init, param_dtype, w_key
        )
        bias = jnp.zeros((out_ch,), dtype=param_dtype)
        skip = (
            Linear(
                in_size=in_ch,
                out_size=out_ch,
                activation=None,
                use_bias=False,
                rwf=False,
                dtype=param_dtype,
                key=s_key,
            )
            if residual and in_ch != out_ch
            else None
        )
        heat_log_scales = (
            _inverse_softplus(spec.heat_scales, param_dtype)
            if spec.kind == "heat"
            else None
        )

        self.weight = weight
        self.bias = bias
        self.skip = skip
        self.heat_log_scales = heat_log_scales
        self.filter_spec = spec
        self.activation = act
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.residual = residual

    def _apply_single(
        self,
        section: Array,
        operator: SheafLaplacianOperator,
        /,
    ) -> Array:
        work_dtype = canonical_dtype(
            join_precision_dtype(section.dtype, self.weight.dtype, operator.target.dtype)
        )
        real_dt = _real_dtype_of(work_dtype)
        is_complex = bool(jnp.issubdtype(work_dtype, jnp.complexfloating))
        can_use_modal = (
            operator.transport.supports_modal_fast_path
            and operator.transport.is_unitary
            and operator.fiber_metrics is None
            and operator.fiber_mask is None
            and self.filter_spec.kind in ("chebyshev", "monomial")
            and not is_complex
            and section.shape[1] >= 2
        )
        if can_use_modal:
            filtered = _apply_modal_filter(
                section, operator, self.weight, self.filter_spec
            )
        else:
            cast_sec = section.astype(work_dtype)
            match self.filter_spec.kind:
                case "chebyshev":
                    filtered = _apply_chebyshev_general(
                        cast_sec, operator, self.weight, self.filter_spec, real_dt
                    )
                case "monomial":
                    filtered = _apply_monomial_general(
                        cast_sec, operator, self.weight, self.filter_spec.order
                    )
                case "heat":
                    if self.heat_log_scales is None:
                        raise RuntimeError(
                            "Heat filter layer is missing heat_log_scales."
                        )
                    filtered = _apply_heat_general(
                        cast_sec, operator, self.weight, self.heat_log_scales, real_dt
                    )
                case "rational":
                    filtered = _apply_rational_general(
                        cast_sec,
                        operator,
                        self.weight,
                        self.filter_spec.rational_poles,
                        real_dt,
                        is_complex,
                    )
                case _:
                    assert_never(self.filter_spec.kind)

        bias_cast = self.bias.astype(filtered.dtype).reshape((1, 1, self.out_channels))
        out = filtered + bias_cast
        if self.residual:
            res = (
                section.astype(out.dtype)
                if self.skip is None
                else _apply_linear_preserving_complex(self.skip, section).astype(
                    out.dtype
                )
            )
            out = out + res
        return _apply_activation_preserving_complex(self.activation, out)

    def __call__(
        self,
        values: ArrayLike,
        operator: SheafLaplacianOperator,
        /,
    ) -> Array:
        if not isinstance(operator, SheafLaplacianOperator):
            raise TypeError("operator must be a SheafLaplacianOperator.")
        vals = _inexact_array(values, "values")
        if vals.ndim < 3:
            raise ValueError(
                "values must have shape (..., num_nodes, fiber_dim, in_channels); "
                f"got {vals.shape!r}."
            )
        expected_tail = (operator.num_nodes, operator.fiber_dim, self.in_channels)
        if vals.shape[-3:] != expected_tail:
            raise ValueError(
                f"values trailing shape {vals.shape[-3:]!r} must match "
                f"(num_nodes, fiber_dim, in_channels)={expected_tail!r}."
            )
        batch_shape = vals.shape[:-3]
        if not batch_shape:
            return self._apply_single(vals, operator)
        flat_batch = math.prod(batch_shape)
        flat_vals = vals.reshape((flat_batch, *expected_tail))
        mapped = jax.vmap(lambda sec: self._apply_single(sec, operator))(flat_vals)
        return mapped.reshape(
            (*batch_shape, operator.num_nodes, operator.fiber_dim, self.out_channels)
        )


def _scatter_single_graph(
    values: Array,
    mapping: Array,
    valid: Array,
    entity_count: int,
    /,
) -> Array:
    flat_map = mapping.reshape((-1,))
    flat_valid = valid.reshape((-1,))
    safe_map = jnp.maximum(flat_map, jnp.asarray(0, dtype=flat_map.dtype))
    trailing = values.shape[mapping.ndim :]
    flat_vals = values.reshape((-1, *trailing))
    mask = flat_valid.reshape((-1,) + (1,) * len(trailing))
    updates = jnp.where(mask, flat_vals, jnp.zeros((), dtype=values.dtype))
    output = jnp.zeros((entity_count, *trailing), dtype=values.dtype)
    return output.at[safe_map].add(updates)


def _hilbert_bundle_contract_configuration(
    model: HilbertBundleOperator,
    /,
) -> tuple[tuple[str, object], ...]:
    all_inductive = all(transport.is_inductive for transport in model.transports)
    return (
        ("inductive_transport", all_inductive),
        ("normalization", model.normalization),
        ("point_cloud_graph", model.point_cloud_bandwidth is not None),
    )


def _slice_single_case(
    batch: OperatorBatch,
    index: tuple[int, ...],
    /,
) -> OperatorBatch:
    sliced = batch
    for idx in index:
        sliced = slice_operator_batch(sliced, idx, axis=0)
    return sliced


def _predict_hilbert_bundle_operator(
    model: HilbertBundleOperator,
    batch: OperatorBatch,
    key: EvalKey,
    /,
) -> OperatorPrediction:
    values = model.__call_operator_batch__(batch, key=key)
    query_name = batch.single_query_name()
    query = batch.query(query_name)
    prefix = batch.case_shape + query.sample_shape
    trailing = values.shape[len(prefix) :]
    if model.raw_fiber_dim is None:
        if len(trailing) == 1:
            spec = OperatorOutputSpec(trailing[0])
        elif not trailing:
            spec = OperatorOutputSpec("scalar")
        else:
            spec = OperatorOutputSpec(math.prod(trailing))
            values = values.reshape(prefix + (math.prod(trailing),))
    else:
        spec = model.operator_output_specs["output"]
        if (
            len(spec.channel_shape) == 1
            and len(trailing) == 2
            and model.out_raw_fiber_dim is not None
            and trailing == (model.out_raw_fiber_dim, model.out_channels)
            and math.prod(trailing) == spec.channel_shape[0]
        ):
            values = values.reshape(prefix + spec.channel_shape)
    return OperatorPrediction.from_field(
        "output",
        values,
        query_name,
        query,
        spec=spec,
        case_axes=batch.case_axes,
        case_shape=batch.case_shape,
    )


def _resolve_transports(
    transport: AbstractEdgeTransport | Sequence[AbstractEdgeTransport],
    depth: int,
    /,
) -> tuple[tuple[AbstractEdgeTransport, ...], bool]:
    if isinstance(transport, AbstractEdgeTransport):
        return (transport,), True
    if isinstance(transport, Sequence) and not isinstance(transport, (str, bytes)):
        transports = tuple(transport)
        if not transports or any(
            not isinstance(item, AbstractEdgeTransport) for item in transports
        ):
            raise TypeError(
                "transport sequence must contain AbstractEdgeTransport instances."
            )
        if len(transports) != depth:
            raise ValueError(
                f"Per-layer transport sequence length ({len(transports)}) must equal "
                f"depth ({depth})."
            )
        return transports, False
    raise TypeError(
        "transport must be an AbstractEdgeTransport or a sequence of length depth."
    )


def _resolve_encoded_fiber_dim(
    transports: tuple[AbstractEdgeTransport, ...],
    codec: AbstractFiberCodec,
    explicit_fiber_dim: int | None,
    /,
) -> int | None:
    candidates: list[tuple[str, int]] = []
    if explicit_fiber_dim is not None:
        candidates.append(
            ("fiber_dim", positive_integer(explicit_fiber_dim, "fiber_dim"))
        )
    if codec.encoded_fiber_dim is not None:
        candidates.append(("fiber_codec.encoded_fiber_dim", codec.encoded_fiber_dim))
    for idx, item in enumerate(transports):
        if item.source_fiber_dim is not None:
            candidates.append(
                (f"transports[{idx}].source_fiber_dim", item.source_fiber_dim)
            )
    if not candidates:
        return None
    first_name, first_val = candidates[0]
    for other_name, other_val in candidates[1:]:
        if other_val != first_val:
            raise ValueError(
                f"{other_name} ({other_val}) disagrees with {first_name} ({first_val})."
            )
    return first_val


def _resolve_fiber_dimensions(
    transports: tuple[AbstractEdgeTransport, ...],
    codec: AbstractFiberCodec,
    explicit_fiber_dim: int | None,
    flatten_fiber_readout: bool,
    /,
) -> tuple[int | None, int | None, int | None, int | None]:
    encoded_dim = _resolve_encoded_fiber_dim(transports, codec, explicit_fiber_dim)
    if isinstance(codec, IdentityFiberCodec):
        raw_dim = encoded_dim
        out_raw_dim: int | None = 1 if flatten_fiber_readout else encoded_dim
    else:
        raw_dim = codec.raw_fiber_dim
        out_raw_dim = 1 if flatten_fiber_readout else codec.out_raw_fiber_dim

    if flatten_fiber_readout:
        if encoded_dim is None:
            raise ValueError(
                "flatten_fiber_readout=True requires a fixed encoded fiber_dim."
            )
        out_fiber_dim: int | None = 1
    else:
        out_fiber_dim = encoded_dim

    return raw_dim, encoded_dim, out_fiber_dim, out_raw_dim


def _validate_optional_nonempty_str(value: str | None, name: str, /) -> str | None:
    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError(f"{name} must be a nonempty string or None.")
    return value


def _validate_point_cloud_options(
    bandwidth: float | None,
    k: int | None,
    alpha: float,
    /,
) -> tuple[float | None, int | None, float]:
    pc_bw = (
        None
        if bandwidth is None
        else _require_positive_float(bandwidth, "point_cloud_bandwidth")
    )
    pc_k = None if k is None else positive_integer(k, "point_cloud_k")
    pc_alpha = _require_finite_float(alpha, "point_cloud_alpha")
    if pc_alpha < 0.0 or pc_alpha > 1.0:
        raise ValueError(f"point_cloud_alpha must lie in [0.0, 1.0]; got {pc_alpha}.")
    return pc_bw, pc_k, pc_alpha


def _build_operator_modules(
    *,
    in_ch: int,
    out_ch: int,
    width: int,
    depth: int,
    spec: BundleFilterSpec,
    activation: Callable[[Array], Array] | None,
    residual: bool,
    init_mode: BundleInitKind,
    encoded_dim: int | None,
    flatten_fiber_readout: bool,
    param_dtype: DTypeLike,
    key: PRNGKey,
) -> tuple[Linear, tuple[HilbertBundleConvLayer, ...], Linear]:
    keys = jr.split(key, depth + 2)
    lift = Linear(
        in_size=in_ch,
        out_size=width,
        activation=None,
        rwf=False,
        dtype=param_dtype,
        key=keys[0],
    )
    layers = tuple(
        HilbertBundleConvLayer(
            width,
            width,
            filter_spec=spec,
            activation=activation,
            residual=residual,
            init_mode=init_mode,
            dtype=param_dtype,
            key=keys[1 + idx],
        )
        for idx in range(depth)
    )
    readout_in = (
        encoded_dim * width
        if flatten_fiber_readout and encoded_dim is not None
        else width
    )
    readout = Linear(
        in_size=readout_in,
        out_size=out_ch,
        activation=None,
        rwf=False,
        dtype=param_dtype,
        key=keys[-1],
    )
    return lift, layers, readout


def _masked_complete_point_cloud_graph(
    coords: Array,
    node_mask: Array,
    bandwidth: float,
    alpha: float,
    /,
) -> tuple[GraphIR, Array]:
    """Build a JIT-safe complete heat-kernel graph excluding masked-out nodes."""
    n_nodes = coords.shape[0]
    safe_coords = jnp.where(node_mask[:, None], coords, jnp.zeros((), dtype=coords.dtype))
    base = manifold_heat_kernel_graph(
        safe_coords,
        bandwidth=bandwidth,
        connectivity="complete",
        alpha=0.0,
    )
    graph = base.graph
    senders = graph.senders
    receivers = graph.receivers
    if senders is None or receivers is None or senders.shape[0] == 0:
        return graph.replace(node_mask=node_mask, validate=True), safe_coords

    edge_mask = node_mask[senders] & node_mask[receivers]
    if not isinstance(graph.edges, Mapping) or "weight" not in graph.edges:
        raise ValueError("Expected heat-kernel graph edges to include 'weight'.")
    raw_kernel = jnp.asarray(graph.edges["weight"])
    zero = jnp.zeros((), dtype=raw_kernel.dtype)
    active_kernel = jnp.where(edge_mask, raw_kernel, zero)
    if alpha > 0.0:
        relation = EdgeRelation(
            senders,
            receivers,
            source_size=n_nodes,
            target_size=n_nodes,
            valid=edge_mask,
        )
        density = jnp.ones((n_nodes,), dtype=active_kernel.dtype) + route_reduce(
            relation, active_kernel
        )
        q_alpha = jnp.power(density, jnp.asarray(alpha, dtype=active_kernel.dtype))
        weights = jnp.where(
            edge_mask,
            active_kernel / (q_alpha[senders] * q_alpha[receivers]),
            zero,
        )
    else:
        weights = active_kernel
    edges = dict(graph.edges)
    edges["weight"] = weights
    return (
        graph.replace(
            edges=edges,
            node_mask=node_mask,
            edge_mask=edge_mask,
            validate=True,
        ),
        safe_coords,
    )


def _masked_knn_point_cloud_graph(
    coords: Array,
    node_mask: Array,
    bandwidth: float,
    k: int,
    alpha: float,
    /,
) -> tuple[GraphIR, Array]:
    """Build a kNN heat-kernel graph strictly on active unmasked points."""
    if isinstance(node_mask, jcore.Tracer) or isinstance(coords, jcore.Tracer):
        raise TypeError(
            "Point-cloud kNN mode with masks requires concrete points and masks "
            "(use point_cloud_k=None under jax.jit)."
        )
    n_nodes = coords.shape[0]
    safe_coords = jnp.where(node_mask[:, None], coords, jnp.zeros((), dtype=coords.dtype))
    active_idx = np.flatnonzero(np.asarray(node_mask, dtype=np.bool_))
    if active_idx.size <= 1:
        empty_idx = jnp.zeros((0,), dtype=jnp.int32)
        graph = GraphIR(
            nodes={"coordinates": safe_coords},
            edges={"weight": jnp.zeros((0,), dtype=safe_coords.dtype)},
            senders=empty_idx,
            receivers=empty_idx,
            n_node=jnp.asarray([n_nodes], dtype=jnp.int32),
            n_edge=jnp.asarray([0], dtype=jnp.int32),
            node_mask=node_mask,
            validate=True,
        )
        return graph, safe_coords

    idx_arr = jnp.asarray(active_idx, dtype=jnp.int32)
    active_coords = safe_coords[idx_arr]
    k_eff = k if active_idx.size == n_nodes else min(k, active_idx.size - 1)
    sub = manifold_heat_kernel_graph(
        active_coords,
        bandwidth=bandwidth,
        connectivity="knn",
        k=k_eff,
        alpha=alpha,
    )
    empty_idx = jnp.zeros((0,), dtype=jnp.int32)
    senders = empty_idx if sub.graph.senders is None else idx_arr[sub.graph.senders]
    receivers = empty_idx if sub.graph.receivers is None else idx_arr[sub.graph.receivers]
    graph = GraphIR(
        nodes={"coordinates": safe_coords},
        edges=sub.graph.edges,
        senders=senders,
        receivers=receivers,
        n_node=jnp.asarray([n_nodes], dtype=jnp.int32),
        n_edge=jnp.asarray([senders.shape[0]], dtype=jnp.int32),
        node_mask=node_mask,
        validate=True,
    )
    return graph, safe_coords


@final
class HilbertBundleOperator(AbstractOperatorModel):
    """Neural operator on sections of a discrete Hilbert bundle / cellular sheaf."""

    operator_architecture: ClassVar[str | None] = "HilbertBundleOperator"
    _operator_contract_configuration: ClassVar = staticmethod(
        _hilbert_bundle_contract_configuration
    )
    _operator_prediction_builder: ClassVar = staticmethod(
        _predict_hilbert_bundle_operator
    )

    transports: tuple[AbstractEdgeTransport, ...]
    fiber_codec: AbstractFiberCodec
    lift: Linear | None
    layers: tuple[HilbertBundleConvLayer, ...]
    readout: Linear
    shared_transport: bool = eqx.field(static=True)
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    fiber_dim: int | None = eqx.field(static=True)
    out_fiber_dim: int | None = eqx.field(static=True)
    raw_fiber_dim: int | None = eqx.field(static=True)
    out_raw_fiber_dim: int | None = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    normalization: SheafNormalization = eqx.field(static=True)
    source_name: str | None = eqx.field(static=True)
    edge_weight_key: str | None = eqx.field(static=True)
    edge_semantics: GraphEdgeSemantics = eqx.field(static=True)
    point_cloud_bandwidth: float | None = eqx.field(static=True)
    point_cloud_k: int | None = eqx.field(static=True)
    point_cloud_alpha: float = eqx.field(static=True)
    flatten_fiber_readout: bool = eqx.field(static=True)

    def __init__(
        self,
        transport: AbstractEdgeTransport | Sequence[AbstractEdgeTransport],
        /,
        *,
        fiber_dim: int | None = None,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 16,
        depth: int = 2,
        filter_spec: BundleFilterSpec | None = None,
        fiber_codec: AbstractFiberCodec | None = None,
        normalization: SheafNormalization = "symmetric",
        activation: Callable[[Array], Array] | None = jax.nn.gelu,
        residual: bool = True,
        init_mode: BundleInitKind = "near_identity",
        source_name: str | None = None,
        edge_weight_key: str | None = None,
        edge_semantics: GraphEdgeSemantics = "reciprocal",
        point_cloud_bandwidth: float | None = None,
        point_cloud_k: int | None = None,
        point_cloud_alpha: float = 0.0,
        flatten_fiber_readout: bool = False,
        dtype: DTypeLike | None = None,
        key: PRNGKey = DOC_KEY0,
    ) -> None:
        in_ch = positive_integer(in_channels, "in_channels")
        out_ch = positive_integer(out_channels, "out_channels")
        resolved_width = positive_integer(width, "width")
        resolved_depth = positive_integer(depth, "depth")
        parsed_norm = parse(normalization, SheafNormalization, "normalization")
        parsed_sem = parse(edge_semantics, GraphEdgeSemantics, "edge_semantics")
        parsed_key = parse(key, PRNGKey, "key")
        if not isinstance(flatten_fiber_readout, bool):
            raise TypeError("flatten_fiber_readout must be a bool.")
        resolved_source = _validate_optional_nonempty_str(source_name, "source_name")
        resolved_weight_key = _validate_optional_nonempty_str(
            edge_weight_key, "edge_weight_key"
        )
        pc_bw, pc_k, pc_alpha = _validate_point_cloud_options(
            point_cloud_bandwidth, point_cloud_k, point_cloud_alpha
        )

        transports, shared = _resolve_transports(transport, resolved_depth)
        codec: AbstractFiberCodec = (
            IdentityFiberCodec() if fiber_codec is None else fiber_codec
        )
        if not isinstance(codec, AbstractFiberCodec):
            raise TypeError("fiber_codec must be an AbstractFiberCodec or None.")
        spec = BundleFilterSpec() if filter_spec is None else filter_spec
        if not isinstance(spec, BundleFilterSpec):
            raise TypeError("filter_spec must be a BundleFilterSpec or None.")

        raw_dim, encoded_dim, out_fiber_dim, out_raw_dim = _resolve_fiber_dimensions(
            transports, codec, fiber_dim, flatten_fiber_readout
        )
        param_dtype = (
            jnp.float64
            if dtype is None
            else canonical_dtype(real_precision_dtype_name(dtype))
        )
        lift, layers, readout = _build_operator_modules(
            in_ch=in_ch,
            out_ch=out_ch,
            width=resolved_width,
            depth=resolved_depth,
            spec=spec,
            activation=activation,
            residual=residual,
            init_mode=init_mode,
            encoded_dim=encoded_dim,
            flatten_fiber_readout=flatten_fiber_readout,
            param_dtype=param_dtype,
            key=parsed_key,
        )

        self.transports = transports
        self.fiber_codec = codec
        self.lift = lift
        self.layers = layers
        self.readout = readout
        self.shared_transport = shared
        self.in_size = in_ch if raw_dim is None else raw_dim * in_ch
        self.out_size = (
            out_ch
            if flatten_fiber_readout or out_raw_dim is None
            else out_raw_dim * out_ch
        )
        self.fiber_dim = encoded_dim
        self.out_fiber_dim = out_fiber_dim
        self.raw_fiber_dim = raw_dim
        self.out_raw_fiber_dim = out_raw_dim
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.width = resolved_width
        self.depth = resolved_depth
        self.normalization = parsed_norm
        self.source_name = resolved_source
        self.edge_weight_key = resolved_weight_key
        self.edge_semantics = parsed_sem
        self.point_cloud_bandwidth = pc_bw
        self.point_cloud_k = pc_k
        self.point_cloud_alpha = pc_alpha
        self.flatten_fiber_readout = flatten_fiber_readout

    @property
    def transport(self) -> AbstractEdgeTransport | tuple[AbstractEdgeTransport, ...]:
        """Return the shared transport or the per-layer transport tuple."""
        return self.transports[0] if self.shared_transport else self.transports

    def _transport_for_layer(self, layer_index: int, /) -> AbstractEdgeTransport:
        if layer_index < 0 or layer_index >= self.depth:
            raise ValueError(
                f"layer_index ({layer_index}) must lie in [0, {self.depth})."
            )
        return (
            self.transports[0] if self.shared_transport else self.transports[layer_index]
        )

    def _source(self, batch: OperatorBatch, /) -> FunctionSamples:
        if self.source_name is not None:
            return batch.function_input(self.source_name)
        candidates = tuple(
            samples
            for samples in batch.inputs.values()
            if isinstance(samples, FunctionSamples) and samples.values is not None
        )
        if len(candidates) != 1:
            raise ValueError(
                "HilbertBundleOperator requires source_name when the batch does not "
                "contain exactly one valued FunctionSamples input."
            )
        return candidates[0]

    def _unpack_section_values(
        self,
        values: Array,
        case_shape: tuple[int, ...],
        sample_shape: tuple[int, ...],
        expected_channels: int,
        expected_raw_dim: int | None,
        /,
    ) -> tuple[Array, int, bool]:
        prefix_ndim = len(case_shape) + len(sample_shape)
        if tuple(values.shape[:prefix_ndim]) != case_shape + sample_shape:
            raise ValueError(
                f"Values leading shape {values.shape[:prefix_ndim]!r} must match "
                f"{(case_shape + sample_shape)!r}."
            )
        trailing = tuple(values.shape[prefix_ndim:])
        if len(trailing) == 2:
            raw_d, channels = trailing
            if channels != expected_channels:
                raise ValueError(
                    f"Input channel count ({channels}) must match expected "
                    f"({expected_channels})."
                )
            if expected_raw_dim is not None and raw_d != expected_raw_dim:
                raise ValueError(
                    f"Input fiber dimension ({raw_d}) must match expected "
                    f"({expected_raw_dim})."
                )
            return values, raw_d, True
        if len(trailing) == 1:
            flat_feat = trailing[0]
            if flat_feat % expected_channels != 0:
                raise ValueError(
                    f"Flattened feature size ({flat_feat}) is not divisible by "
                    f"channels ({expected_channels})."
                )
            raw_d = flat_feat // expected_channels
            if expected_raw_dim is not None and raw_d != expected_raw_dim:
                raise ValueError(
                    f"Input feature size ({flat_feat}) implies raw_fiber_dim={raw_d}, "
                    f"expected {expected_raw_dim}."
                )
            reshaped = values.reshape(
                (*case_shape, *sample_shape, raw_d, expected_channels)
            )
            return reshaped, raw_d, False
        if not trailing and expected_channels == 1 and expected_raw_dim in (None, 1):
            return values.reshape((*case_shape, *sample_shape, 1, 1)), 1, False
        raise ValueError(
            f"Unsupported trailing value shape {trailing!r} for HilbertBundleOperator."
        )

    def _resolve_topology_graph(
        self,
        source: FunctionSamples,
        /,
    ) -> tuple[GraphIR, Array | None, str | None]:
        topology = source.topology
        if topology is None or topology.entity != "node":
            raise ValueError(
                "HilbertBundleOperator requires node-entity topology mappings."
            )
        if topology.case_shape:
            raise ValueError(
                "Expected a single-case or shared topology for single-graph resolution."
            )
        shared_mask = (
            source.mask
            if source.mask is not None and source.mask.ndim == len(source.sample_shape)
            else None
        )
        shared_quad = (
            source.quadrature_weights
            if source.quadrature_weights is not None
            and source.quadrature_weights.ndim == len(source.sample_shape)
            else None
        )
        geom_samples = FunctionSamples(
            values=None,
            coordinates=source.coordinates,
            quadrature_weights=shared_quad,
            mask=shared_mask,
            topology=topology,
        )
        graph = operator_graph_from_samples(geom_samples, case_shape=())
        if (
            shared_mask is not None
            and isinstance(graph.nodes, Mapping)
            and "sample_mask" in graph.nodes
        ):
            sample_node_mask = jnp.asarray(graph.nodes["sample_mask"], dtype=jnp.bool_)
            merged_node_mask = (
                sample_node_mask
                if graph.node_mask is None
                else (graph.node_mask.astype(jnp.bool_) & sample_node_mask)
            )
            graph = graph.replace(node_mask=merged_node_mask, validate=True)
        node_coords: Array | None = None
        if (
            source.coordinates is not None
            and isinstance(graph.nodes, Mapping)
            and "coordinates" in graph.nodes
        ):
            node_coords = jnp.asarray(graph.nodes["coordinates"])
        return graph, node_coords, self.edge_weight_key

    def _resolve_point_cloud_graph(
        self,
        source: FunctionSamples,
        /,
    ) -> tuple[GraphIR, Array | None, str | None]:
        if self.point_cloud_bandwidth is None:
            raise ValueError(
                "HilbertBundleOperator requires native node topology or "
                "point_cloud_bandwidth for point-cloud inputs."
            )
        if source.coordinates is None:
            raise ValueError(
                "HilbertBundleOperator point-cloud mode requires source.coordinates."
            )
        if source.coordinates.ndim != 2:
            raise ValueError(
                "Expected rank-2 coordinates for single-graph point-cloud resolution."
            )
        coords = source.coordinates
        n_nodes = coords.shape[0]
        node_mask = (
            source.mask.astype(jnp.bool_)
            if source.mask is not None and source.mask.ndim == 1
            else None
        )
        weight_key = "weight" if self.edge_weight_key is None else self.edge_weight_key
        if node_mask is not None:
            if n_nodes == 1 or self.point_cloud_k is None:
                graph, safe_coords = _masked_complete_point_cloud_graph(
                    coords,
                    node_mask,
                    self.point_cloud_bandwidth,
                    self.point_cloud_alpha,
                )
            else:
                graph, safe_coords = _masked_knn_point_cloud_graph(
                    coords,
                    node_mask,
                    self.point_cloud_bandwidth,
                    self.point_cloud_k,
                    self.point_cloud_alpha,
                )
            return graph, safe_coords, weight_key

        if n_nodes == 1 or self.point_cloud_k is None:
            result = manifold_heat_kernel_graph(
                coords,
                bandwidth=self.point_cloud_bandwidth,
                connectivity="complete",
                alpha=self.point_cloud_alpha,
            )
        else:
            result = manifold_heat_kernel_graph(
                coords,
                bandwidth=self.point_cloud_bandwidth,
                connectivity="knn",
                k=self.point_cloud_k,
                alpha=self.point_cloud_alpha,
            )
        return result.graph, coords, weight_key

    def _resolve_single_graph(
        self,
        source: FunctionSamples,
        /,
    ) -> tuple[GraphIR, Array | None, str | None]:
        if source.topology is not None:
            return self._resolve_topology_graph(source)
        return self._resolve_point_cloud_graph(source)

    def _build_sheaf_operator(
        self,
        graph: GraphIR,
        node_coords: Array | None,
        weight_key: str | None,
        layer_index: int,
        fiber_dim: int,
        /,
    ) -> SheafLaplacianOperator:
        transport = self._transport_for_layer(layer_index)
        base_op = SheafLaplacianOperator(
            graph,
            transport,
            fiber_dim=fiber_dim,
            edge_weight_key=weight_key,
            edge_semantics=self.edge_semantics,
            normalization=self.normalization,
        )
        if not transport.is_inductive or node_coords is None:
            return base_op
        edge_features: Array | None = None
        if (
            isinstance(transport, ContinuousConnectionTransport)
            and transport.edge_feature_dim > 0
        ):
            edge_features = _canonical_graph_edge_features(
                graph, "features", self.edge_semantics
            )
        context = EdgeTransportContext(
            source_coordinates=node_coords[base_op.senders],
            target_coordinates=node_coords[base_op.receivers],
            edge_features=edge_features,
        )
        return eqx.tree_at(
            lambda item: item.transport_context,
            base_op,
            context,
            is_leaf=lambda leaf: leaf is None,
        )

    def _infer_encoded_fiber_dim(
        self,
        source: FunctionSamples,
        case_shape: tuple[int, ...],
        /,
    ) -> int:
        if self.fiber_dim is not None:
            return self.fiber_dim
        if source.values is None:
            raise ValueError("Cannot infer dynamic fiber_dim when source.values is None.")
        _, raw_d, _ = self._unpack_section_values(
            jnp.asarray(source.values),
            case_shape,
            source.sample_shape,
            self.in_channels,
            self.raw_fiber_dim,
        )
        return raw_d

    def _has_per_case_geometry(
        self,
        source: FunctionSamples,
        case_shape: tuple[int, ...],
        /,
    ) -> bool:
        if not case_shape:
            return False
        if source.mask is not None and source.mask.ndim > len(source.sample_shape):
            return True
        if source.topology is not None:
            return bool(source.topology.case_shape)
        return source.coordinates is not None and source.coordinates.ndim > 2

    def transport_operator(
        self,
        batch: OperatorBatch,
        /,
        *,
        layer_index: int = 0,
    ) -> SheafLaplacianOperator:
        """Build the active ``SheafLaplacianOperator`` for one layer on ``batch``."""
        if not isinstance(batch, OperatorBatch):
            raise TypeError("batch must be an OperatorBatch.")
        source = self._source(batch)
        if self._has_per_case_geometry(source, batch.case_shape):
            if math.prod(batch.case_shape) != 1:
                raise ValueError(
                    "transport_operator requires a shared or single-case graph; "
                    "slice the batch per case for varying geometries."
                )
            single_batch = _slice_single_case(batch, (0,) * len(batch.case_shape))
            source = self._source(single_batch)
            case_shape: tuple[int, ...] = ()
        else:
            case_shape = batch.case_shape
        graph, node_coords, weight_key = self._resolve_single_graph(source)
        encoded_dim = self._infer_encoded_fiber_dim(source, case_shape)
        return self._build_sheaf_operator(
            graph, node_coords, weight_key, layer_index, encoded_dim
        )

    def _source_node_sections(
        self,
        batch: OperatorBatch,
        /,
    ) -> tuple[Array, bool]:
        """Unpack and scatter source node sections to ``(*case_shape, N, raw_d, C)``."""
        source = self._source(batch)
        if source.values is None:
            raise ValueError("HilbertBundleOperator source values cannot be None.")
        vals = _inexact_array(source.values, "source.values")
        unpacked, raw_d, explicit_fiber = self._unpack_section_values(
            vals,
            batch.case_shape,
            source.sample_shape,
            self.in_channels,
            self.raw_fiber_dim,
        )
        source_mask = source.mask_array(case_shape=batch.case_shape)
        masked = jnp.where(
            source_mask[..., None, None], unpacked, jnp.zeros((), dtype=unpacked.dtype)
        )
        if source.topology is None:
            return masked, explicit_fiber
        mapping = source.topology.sample_entities
        valid = (mapping >= 0) & source_mask
        entity_count = source.topology.entity_count
        if not batch.case_shape:
            scattered = _scatter_single_graph(masked, mapping, valid, entity_count)
            return scattered, explicit_fiber
        case_count = math.prod(batch.case_shape)
        flat_masked = masked.reshape(
            (case_count, *source.sample_shape, raw_d, self.in_channels)
        )
        flat_valid = valid.reshape((case_count, *source.sample_shape))
        scattered = jax.vmap(
            lambda case_val, case_v: _scatter_single_graph(
                case_val, mapping, case_v, entity_count
            )
        )(flat_masked, flat_valid)
        return scattered.reshape(
            (*batch.case_shape, entity_count, raw_d, self.in_channels)
        ), explicit_fiber

    def _run_shared_graph(
        self,
        batch: OperatorBatch,
        source: FunctionSamples,
        query: FunctionSamples,
        key: EvalKey,
        /,
    ) -> Array:
        graph, node_coords, weight_key = self._resolve_single_graph(source)
        node_values, explicit_fiber = self._source_node_sections(batch)
        encoded, _ = self.fiber_codec.encode(node_values)
        encoded_d = encoded.shape[-2]
        num_nodes = encoded.shape[-3]

        hidden = (
            encoded
            if self.lift is None
            else _apply_linear_preserving_complex(
                self.lift, encoded, key=fold_in_eval_key(key, 0)
            )
        )
        shared_op = (
            self._build_sheaf_operator(graph, node_coords, weight_key, 0, encoded_d)
            if self.shared_transport
            else None
        )
        for idx, layer in enumerate(self.layers):
            op = (
                shared_op
                if shared_op is not None
                else self._build_sheaf_operator(
                    graph, node_coords, weight_key, idx, encoded_d
                )
            )
            hidden = layer(hidden, op)

        if self.flatten_fiber_readout:
            flat_hidden = hidden.reshape(
                (*batch.case_shape, num_nodes, encoded_d * self.width)
            )
            node_out = _apply_linear_preserving_complex(
                self.readout, flat_hidden, key=fold_in_eval_key(key, 1)
            )
        else:
            fiber_out = _apply_linear_preserving_complex(
                self.readout, hidden, key=fold_in_eval_key(key, 1)
            )
            decoded = self.fiber_codec.decode(fiber_out)
            out_raw_d = decoded.shape[-2]
            node_out = (
                decoded
                if explicit_fiber
                else decoded.reshape(
                    (*batch.case_shape, num_nodes, out_raw_d * self.out_channels)
                )
            )

        if query.topology is not None:
            case_count = math.prod(batch.case_shape) if batch.case_shape else 1
            trailing = node_out.shape[len(batch.case_shape) + 1 :]
            flat_nodes = node_out.reshape((case_count * num_nodes, *trailing))
            return jnp.asarray(
                gather_operator_graph_entities(
                    query, flat_nodes, case_shape=batch.case_shape
                )
            )

        query_mask = query.mask_array(case_shape=batch.case_shape)
        expanded = query_mask.reshape(
            query_mask.shape + (1,) * (node_out.ndim - query_mask.ndim)
        )
        return jnp.where(expanded, node_out, jnp.zeros((), dtype=node_out.dtype))

    def __call_operator_batch__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        source = self._source(batch)
        query = batch.require_single_query()
        if source.values is None:
            raise ValueError("HilbertBundleOperator source values cannot be None.")
        if source.topology is not None:
            if query.topology is None:
                raise ValueError(
                    "HilbertBundleOperator requires query topology when source has topology."
                )
            if source.topology.entity != "node" or query.topology.entity != "node":
                raise ValueError(
                    "HilbertBundleOperator requires node-entity topology mappings."
                )
            if source.topology.graph_fingerprint != query.topology.graph_fingerprint:
                raise ValueError(
                    "HilbertBundleOperator source and query topologies must reference "
                    "the same canonical graph."
                )
        else:
            if query.topology is not None:
                raise ValueError(
                    "HilbertBundleOperator point-cloud mode does not accept topology-only queries."
                )
            if source.sample_shape != query.sample_shape:
                raise ValueError(
                    "HilbertBundleOperator point-cloud mode requires coincident source "
                    f"and query sample shapes; got {source.sample_shape!r} and "
                    f"{query.sample_shape!r}."
                )

        if self._has_per_case_geometry(source, batch.case_shape):
            case_indices = np.ndindex(batch.case_shape)
            outputs = [
                self._run_shared_graph(
                    sliced := _slice_single_case(batch, index),
                    self._source(sliced),
                    sliced.require_single_query(),
                    fold_in_eval_key(key, flat_idx),
                )
                for flat_idx, index in enumerate(case_indices)
            ]
            stacked = jnp.stack(outputs, axis=0)
            return stacked.reshape((*batch.case_shape, *stacked.shape[1:]))

        return self._run_shared_graph(batch, source, query, key)

    def __call__(
        self,
        batch: OperatorBatch,
        /,
        *,
        key: EvalKey = DOC_KEY0,
    ) -> Array:
        if not isinstance(batch, OperatorBatch):
            raise TypeError("HilbertBundleOperator requires an OperatorBatch.")
        return self.__call_operator_batch__(batch, key=key)

    def _value_regularity(self) -> DerivativeRegularity | None:
        lift_reg = AFFINE if self.lift is None else self.lift._value_regularity()
        layer_regs = tuple(
            compose_regularity(AFFINE, activation_regularity(layer.activation))
            for layer in self.layers
        )
        return compose_regularity(
            AFFINE,
            lift_reg,
            *layer_regs,
            self.readout._value_regularity(),
            AFFINE,
        )


for _artifact_type in (
    BundleFilterSpec,
    IdentityFiberCodec,
    FourierFiberCodec,
    BasisTransformFiberCodec,
    FunctionFrameFiberCodec,
    HilbertBundleConvLayer,
):
    register_artifact_value(
        f"phydrax.operator.layer:{_artifact_type.__name__}",
        _artifact_type,
    )

del _artifact_type


__all__ = [
    "AbstractFiberCodec",
    "BasisTransformFiberCodec",
    "BundleFilterKind",
    "BundleFilterSpec",
    "BundleInitKind",
    "FiberDim",
    "FourierFiberCodec",
    "FunctionFrameFiberCodec",
    "HilbertBundleConvLayer",
    "HilbertBundleOperator",
    "IdentityFiberCodec",
    "InChannelDim",
    "NodeDim",
    "OrderDim",
    "OutChannelDim",
]
