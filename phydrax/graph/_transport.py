#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Matrix-free per-edge fiber transports and analytical circulant projection."""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core as jcore
import jax.numpy as jnp
import jax.scipy.linalg as jspla
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .. import ein
from .._dtype_names import (
    canonical_dtype,
    complex_precision_dtype,
    inexact_result_type,
    join_precision_dtype,
)
from .._model import register_artifact_value
from .._strict import StrictModule
from .._trainable import fixed_field, NonTrainableState, parameter_field, ParameterOwner
from .._validation import finite_real_scalar, nonnegative_integer, positive_integer
from ..linalg import prepare_local_block_factorization, solve_local_blocks_detailed
from ..nn.models import MLP
from ..nn.parameters import OrthogonalParameterization, OrthogonalTransform
from ..typing import Bool, Float, parse, PRNGKey, Scalar


EdgeTransportKind: TypeAlias = Literal[
    "identity",
    "delay",
    "circulant",
    "diagonal",
    "low_rank_cayley",
    "orthogonal",
    "fixed_matrix",
    "general",
    "continuous_connection",
]
ContinuousConnectionHead: TypeAlias = Literal[
    "delay",
    "circulant",
    "low_rank_cayley",
    "orthogonal",
]


def _require_positive_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be strictly positive; got {result}.")
    return result


def _require_nonnegative_float(value: object, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative; got {result}.")
    return result


def _real_dtype_of(dtype: DTypeLike, /) -> np.dtype:
    resolved = canonical_dtype(dtype)
    if jnp.issubdtype(resolved, jnp.complexfloating):
        return jnp.empty((), dtype=resolved).real.dtype
    if jnp.issubdtype(resolved, jnp.floating):
        return resolved
    return inexact_result_type(resolved)


def _complex_dtype_of(real_dtype: DTypeLike, /) -> np.dtype:
    return canonical_dtype(complex_precision_dtype(real_dtype))


def _real_float_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.bool_:
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.number):
        raise TypeError(f"{name} must have a real numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(inexact_result_type(array.dtype))
    return array


def _inexact_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.bool_ or not jnp.issubdtype(array.dtype, jnp.number):
        raise TypeError(f"{name} must have a numeric dtype; got {array.dtype!r}.")
    if not jnp.issubdtype(array.dtype, jnp.inexact):
        array = array.astype(inexact_result_type(array.dtype))
    return array


def _as_edge_fiber_values(
    values: ArrayLike,
    /,
    *,
    expected_edges: int | None,
    expected_fiber: int | None,
    name: str = "values",
) -> Array:
    array = _inexact_array(values, name)
    if array.ndim < 2:
        raise ValueError(
            f"{name} must have shape (num_edges, fiber_dim, *payload); "
            f"got {array.shape!r}."
        )
    if array.shape[1] < 1:
        raise ValueError(
            f"{name} fiber dimension must be positive; got {array.shape[1]}."
        )
    if expected_edges is not None and array.shape[0] != expected_edges:
        raise ValueError(
            f"{name} edge count ({array.shape[0]}) does not match expected "
            f"num_edges ({expected_edges})."
        )
    if expected_fiber is not None and array.shape[1] != expected_fiber:
        raise ValueError(
            f"{name} fiber dimension ({array.shape[1]}) does not match expected "
            f"fiber_dim ({expected_fiber})."
        )
    return array


def _as_modal_values(
    modal_values: ArrayLike,
    /,
    *,
    expected_edges: int | None,
    expected_modes: int | None,
) -> Array:
    array = _inexact_array(modal_values, "modal_values")
    if array.ndim < 2:
        raise ValueError(
            "modal_values must have shape (num_edges, num_modes, *payload); "
            f"got {array.shape!r}."
        )
    if array.shape[1] < 1:
        raise ValueError(
            f"modal_values mode count must be positive; got {array.shape[1]}."
        )
    if expected_edges is not None and array.shape[0] != expected_edges:
        raise ValueError(
            f"modal_values edge count ({array.shape[0]}) does not match expected "
            f"num_edges ({expected_edges})."
        )
    if expected_modes is not None and array.shape[1] != expected_modes:
        raise ValueError(
            f"modal_values mode count ({array.shape[1]}) does not match expected "
            f"mode count ({expected_modes})."
        )
    return array


def _unit_complex_phase(angles: Array, /) -> Array:
    """Compute ``cos(angles) + i sin(angles)`` while preserving real precision."""
    return jax.lax.complex(jnp.cos(angles), jnp.sin(angles))


def _strict_packed_dimension(size: int, name: str, /) -> int:
    discriminant = 1 + 8 * size
    root = math.isqrt(discriminant)
    dimension = (1 + root) // 2
    if root * root != discriminant or dimension * (dimension - 1) // 2 != size:
        raise ValueError(
            f"{name} requires trailing strict-triangle size d(d - 1)/2; got {size}."
        )
    return dimension


def _square_dimension(size: int, name: str, /) -> int:
    dimension = math.isqrt(size)
    if dimension < 1 or dimension * dimension != size:
        raise ValueError(
            f"{name} requires trailing square size d^2 with d >= 1; got {size}."
        )
    return dimension


def _default_band_assignment(num_free: int, num_bands: int, /) -> Array:
    """Assign ``num_free`` frequency bins to ``num_bands`` contiguous equal-width bands."""
    indices = jnp.arange(num_free, dtype=jnp.int32)
    return (indices * num_bands // num_free).astype(jnp.int32)


def _resolve_explicit_band_count(
    bands: Array,
    num_params: int | None,
    num_bands: int | None,
    /,
) -> int:
    if num_bands is not None:
        return positive_integer(num_bands, "num_bands")
    if num_params is not None:
        return positive_integer(num_params, "num_bands")
    if isinstance(bands, jcore.Tracer):
        raise ValueError("num_bands must be provided when band_assignment is traced.")
    resolved = int(np.asarray(jnp.max(bands))) + 1
    if resolved < 1:
        raise ValueError("band_assignment must contain nonnegative band indices.")
    return resolved


def _validate_explicit_band_assignment(
    band_assignment: ArrayLike,
    num_free: int,
    num_params: int | None,
    num_bands: int | None,
    /,
) -> tuple[int, Array]:
    raw_bands = jnp.asarray(band_assignment)
    if raw_bands.dtype == jnp.bool_ or not jnp.issubdtype(raw_bands.dtype, jnp.integer):
        raise TypeError(
            f"band_assignment must have an integer dtype; got {raw_bands.dtype!r}."
        )
    if raw_bands.ndim != 1 or raw_bands.shape[0] != num_free:
        raise ValueError(
            f"band_assignment must have shape ({num_free},); got {raw_bands.shape!r}."
        )
    bands = raw_bands.astype(jnp.int32)
    resolved_bands = _resolve_explicit_band_count(bands, num_params, num_bands)
    if num_params is not None and num_params != resolved_bands:
        raise ValueError(
            f"phases trailing size ({num_params}) must equal num_bands "
            f"({resolved_bands})."
        )
    if not isinstance(bands, jcore.Tracer) and (
        bool(jnp.any(bands < 0)) or bool(jnp.any(bands >= resolved_bands))
    ):
        raise ValueError(f"band_assignment entries must lie in [0, {resolved_bands}).")
    return resolved_bands, bands


def _resolve_circulant_bands(
    num_free: int,
    num_params: int | None,
    *,
    num_bands: int | None,
    band_assignment: ArrayLike | None,
) -> tuple[int | None, Array | None]:
    if band_assignment is None and num_bands is None:
        if num_params is not None and num_params != num_free:
            raise ValueError(
                f"Expected {num_free} unbanded phase parameters for fiber_dim; "
                f"got {num_params}."
            )
        return None, None
    if band_assignment is not None:
        return _validate_explicit_band_assignment(
            band_assignment, num_free, num_params, num_bands
        )
    resolved_bands = positive_integer(num_bands, "num_bands")
    if resolved_bands > num_free:
        raise ValueError(
            f"num_bands ({resolved_bands}) cannot exceed the number of free "
            f"circulant modes ({num_free})."
        )
    if num_params is not None and num_params != resolved_bands:
        raise ValueError(
            f"phases trailing size ({num_params}) must equal num_bands ({resolved_bands})."
        )
    return resolved_bands, _default_band_assignment(num_free, resolved_bands)


def _delay_rfft_spectrum(
    lags: Array,
    fiber_dim: int,
    period: float,
    real_dtype: np.dtype,
    /,
) -> Array:
    """Build exact orthogonal ``rfft`` delay multipliers with pinned DC and Nyquist."""
    lags_cast = lags.astype(real_dtype)
    num_modes = fiber_dim // 2 + 1
    k = jnp.arange(num_modes, dtype=real_dtype)
    scale = jnp.asarray(-2.0 * math.pi / period, dtype=real_dtype)
    omega = scale * k
    if fiber_dim % 2 == 0:
        # Even-length real FFTs have a strictly real Nyquist bin; pinning it to +1
        # keeps irfft(spectrum * rfft(x)) strictly orthogonal (P^T P = I).
        omega = omega.at[-1].set(jnp.asarray(0.0, dtype=real_dtype))
    angles = lags_cast[:, None] * omega[None, :]
    return _unit_complex_phase(angles)


def _circulant_rfft_spectrum(
    phases: Array,
    band_assignment: Array | None,
    fiber_dim: int,
    real_dtype: np.dtype,
    /,
) -> Array:
    """Expand per-edge free or banded phases into an ``rfft`` unitary spectrum."""
    phases_cast = phases.astype(real_dtype)
    free_phases = (
        phases_cast if band_assignment is None else phases_cast[:, band_assignment]
    )
    free_spec = _unit_complex_phase(free_phases)
    ones = jnp.ones((phases_cast.shape[0], 1), dtype=free_spec.dtype)
    if fiber_dim % 2 == 0:
        return jnp.concatenate((ones, free_spec, ones), axis=1)
    return jnp.concatenate((ones, free_spec), axis=1)


def _apply_modal_spectrum(
    modal_values: Array,
    spectrum: Array,
    /,
    *,
    adjoint: bool,
) -> Array:
    complex_dt = _complex_dtype_of(
        _real_dtype_of(
            canonical_dtype(join_precision_dtype(spectrum.dtype, modal_values.dtype))
        )
    )
    spec = spectrum.astype(complex_dt)
    if adjoint:
        spec = jnp.conj(spec)
    expanded = spec.reshape(spectrum.shape + (1,) * (modal_values.ndim - 2))
    return expanded * modal_values.astype(complex_dt)


def _apply_rfft_spectrum(
    values: Array,
    spectrum: Array,
    fiber_dim: int,
    /,
    *,
    adjoint: bool,
) -> Array:
    out_dtype = canonical_dtype(
        join_precision_dtype(_real_dtype_of(spectrum.dtype), values.dtype)
    )
    if any(size == 0 for size in values.shape) or fiber_dim == 1:
        return values.astype(out_dtype)
    real_dt = _real_dtype_of(out_dtype)
    complex_dt = _complex_dtype_of(real_dt)
    spec = spectrum.astype(complex_dt)
    if adjoint:
        spec = jnp.conj(spec)
    expanded = spec.reshape(spectrum.shape + (1,) * (values.ndim - 2))

    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        real_part = jnp.fft.irfft(
            expanded * jnp.fft.rfft(values.real.astype(real_dt), axis=1),
            n=fiber_dim,
            axis=1,
        ).astype(real_dt)
        imag_part = jnp.fft.irfft(
            expanded * jnp.fft.rfft(values.imag.astype(real_dt), axis=1),
            n=fiber_dim,
            axis=1,
        ).astype(real_dt)
        return jax.lax.complex(real_part, imag_part)

    return jnp.fft.irfft(
        expanded * jnp.fft.rfft(values.astype(real_dt), axis=1),
        n=fiber_dim,
        axis=1,
    ).astype(real_dt)


def _contract_edge_matrices(
    matrices: Array,
    values: Array,
    /,
    *,
    adjoint: bool,
) -> Array:
    num_edges, d_out, d_in = matrices.shape
    out_fiber = d_in if adjoint else d_out
    payload_shape = values.shape[2:]
    out_dtype = canonical_dtype(join_precision_dtype(matrices.dtype, values.dtype))

    if num_edges == 0 or any(size == 0 for size in payload_shape):
        return jnp.zeros((num_edges, out_fiber, *payload_shape), dtype=out_dtype)

    values_3d = values.reshape((num_edges, values.shape[1], -1))
    equation = "eio,eip->eop" if adjoint else "eoi,eip->eop"

    if jnp.issubdtype(matrices.dtype, jnp.floating) and jnp.issubdtype(
        out_dtype, jnp.complexfloating
    ):
        real_dt = _real_dtype_of(out_dtype)
        mat_real = matrices.astype(real_dt)
        out_real = ein.contract(equation, mat_real, values_3d.real.astype(real_dt))
        out_imag = ein.contract(equation, mat_real, values_3d.imag.astype(real_dt))
        return jax.lax.complex(out_real, out_imag).reshape(
            (num_edges, out_fiber, *payload_shape)
        )

    mat_cast = matrices.astype(out_dtype)
    if adjoint and jnp.issubdtype(out_dtype, jnp.complexfloating):
        mat_cast = jnp.conj(mat_cast)
    result = ein.contract(equation, mat_cast, values_3d.astype(out_dtype))
    return result.reshape((num_edges, out_fiber, *payload_shape))


def _apply_low_rank_cayley_real(
    left: Array,
    right: Array,
    values_3d: Array,
    /,
    *,
    adjoint: bool,
) -> Array:
    num_edges, _, rank = left.shape
    dtype = left.dtype
    two_r = 2 * rank
    a_factor = jnp.concatenate((left, -right), axis=-1)
    b_factor = jnp.concatenate((right, left), axis=-1)
    gram = ein.contract("edi,edj->eij", b_factor, a_factor)
    eye = jnp.broadcast_to(
        jnp.eye(two_r, dtype=dtype)[None, :, :],
        (num_edges, two_r, two_r),
    )
    # Nonzero eigenvalues of B^T A match skew-symmetric S = A B^T (purely imaginary),
    # so every eigenvalue of I +/- B^T A has real part 1 and is nonsingular everywhere.
    system = eye - gram if adjoint else eye + gram
    rhs = ein.contract("edk,edp->ekp", b_factor, values_3d)
    factorization = prepare_local_block_factorization(
        system,
        relative_pivot_tolerance=0.0,
    )
    solve_result = solve_local_blocks_detailed(factorization, rhs)
    update = ein.contract("edk,ekp->edp", a_factor, solve_result.value)
    two = jnp.asarray(2.0, dtype=dtype)
    out = values_3d + two * update if adjoint else values_3d - two * update
    return eqx.error_if(
        out,
        jnp.any(solve_result.failed_blocks),
        "LowRankCayleyTransport Woodbury linear solve failed.",
    )


def _apply_low_rank_cayley(
    left: Array,
    right: Array,
    values: Array,
    /,
    *,
    adjoint: bool,
) -> Array:
    num_edges, fiber_dim, _ = left.shape
    payload_shape = values.shape[2:]
    out_dtype = canonical_dtype(
        join_precision_dtype(left.dtype, right.dtype, values.dtype)
    )
    if num_edges == 0 or any(size == 0 for size in payload_shape):
        return jnp.zeros((num_edges, fiber_dim, *payload_shape), dtype=out_dtype)

    real_dt = _real_dtype_of(out_dtype)
    left_r = left.astype(real_dt)
    right_r = right.astype(real_dt)
    values_3d = values.reshape((num_edges, fiber_dim, -1))

    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        out_real = _apply_low_rank_cayley_real(
            left_r, right_r, values_3d.real.astype(real_dt), adjoint=adjoint
        )
        out_imag = _apply_low_rank_cayley_real(
            left_r, right_r, values_3d.imag.astype(real_dt), adjoint=adjoint
        )
        return jax.lax.complex(out_real, out_imag).reshape(
            (num_edges, fiber_dim, *payload_shape)
        )

    out_3d = _apply_low_rank_cayley_real(
        left_r, right_r, values_3d.astype(real_dt), adjoint=adjoint
    )
    return out_3d.reshape((num_edges, fiber_dim, *payload_shape))


def _default_transport_dtype(transport: AbstractEdgeTransport, /) -> np.dtype:
    inexact_dtypes = [
        leaf.dtype
        for leaf in jax.tree_util.tree_leaves(transport)
        if eqx.is_inexact_array(leaf)
    ]
    if not inexact_dtypes:
        return canonical_dtype(jnp.float64)
    return canonical_dtype(join_precision_dtype(*inexact_dtypes))


def _infer_context_edges(context: EdgeTransportContext | None, /) -> int | None:
    if context is None:
        return None
    if context.source_coordinates is not None:
        return context.source_coordinates.shape[0]
    if context.target_coordinates is not None:
        return context.target_coordinates.shape[0]
    if context.edge_features is not None:
        return context.edge_features.shape[0]
    return None


def _resolve_dense_edge_count(
    transport: AbstractEdgeTransport,
    num_edges: int | None,
    context: EdgeTransportContext | None,
    /,
) -> int:
    resolved = (
        nonnegative_integer(num_edges, "num_edges") if num_edges is not None else None
    )
    if transport.num_edges is not None:
        if resolved is not None and resolved != transport.num_edges:
            raise ValueError(
                f"num_edges ({resolved}) does not match transport.num_edges "
                f"({transport.num_edges})."
            )
        return transport.num_edges
    context_edges = _infer_context_edges(context)
    if resolved is None:
        resolved = context_edges
    elif context_edges is not None and resolved != context_edges:
        raise ValueError(
            f"num_edges ({resolved}) disagrees with context edge count ({context_edges})."
        )
    if resolved is None:
        raise ValueError(
            "num_edges must be specified when materializing an inductive transport "
            "without edge context."
        )
    return resolved


def _resolve_dense_fiber_dims(
    transport: AbstractEdgeTransport,
    fiber_dim: int | None,
    /,
) -> tuple[int, int]:
    resolved_source = (
        positive_integer(fiber_dim, "fiber_dim") if fiber_dim is not None else None
    )
    if transport.source_fiber_dim is not None:
        if resolved_source is not None and resolved_source != transport.source_fiber_dim:
            raise ValueError(
                f"fiber_dim ({resolved_source}) does not match "
                f"transport.source_fiber_dim ({transport.source_fiber_dim})."
            )
        resolved_source = transport.source_fiber_dim
    if resolved_source is None:
        raise ValueError(
            "fiber_dim must be specified when materializing a dimension-agnostic "
            "transport."
        )
    resolved_target = (
        transport.target_fiber_dim
        if transport.target_fiber_dim is not None
        else resolved_source
    )
    return resolved_source, resolved_target


def _resolve_dense_block_layout(
    transport: AbstractEdgeTransport,
    *,
    num_edges: int | None,
    fiber_dim: int | None,
    dtype: DTypeLike | None,
    context: EdgeTransportContext | None,
    max_bytes: int,
) -> tuple[int, int, int, np.dtype]:
    if context is not None and not isinstance(context, EdgeTransportContext):
        raise TypeError("context must be an EdgeTransportContext or None.")
    limit_bytes = positive_integer(max_bytes, "max_bytes")
    resolved_edges = _resolve_dense_edge_count(transport, num_edges, context)
    resolved_source, resolved_target = _resolve_dense_fiber_dims(transport, fiber_dim)

    if dtype is None:
        probe_dtype = _default_transport_dtype(transport)
    else:
        probe_dtype = canonical_dtype(dtype)
        if not jnp.issubdtype(probe_dtype, jnp.inexact):
            raise TypeError(f"dtype must be inexact; got {probe_dtype!r}.")

    output_itemsize = probe_dtype.itemsize
    if transport._produces_complex_output() and not jnp.issubdtype(
        probe_dtype, jnp.complexfloating
    ):
        output_itemsize = _complex_dtype_of(_real_dtype_of(probe_dtype)).itemsize

    estimated_bytes = resolved_edges * resolved_target * resolved_source * output_itemsize
    if estimated_bytes > limit_bytes:
        raise ValueError(
            f"Materializing dense transport blocks of shape "
            f"({resolved_edges}, {resolved_target}, {resolved_source}) requires "
            f"{estimated_bytes} bytes, exceeding max_bytes={limit_bytes}."
        )
    return resolved_edges, resolved_source, resolved_target, probe_dtype


@final
class EdgeTransportContext(StrictModule, NonTrainableState):
    """Optional geometric and spectral edge context for inductive transports."""

    source_coordinates: Array | None = fixed_field()
    target_coordinates: Array | None = fixed_field()
    edge_features: Array | None = fixed_field()
    fiber_frequencies: Array | None = fixed_field()

    def __init__(
        self,
        source_coordinates: ArrayLike | None = None,
        target_coordinates: ArrayLike | None = None,
        edge_features: ArrayLike | None = None,
        fiber_frequencies: ArrayLike | None = None,
    ) -> None:
        src = (
            None
            if source_coordinates is None
            else _real_float_array(source_coordinates, "source_coordinates")
        )
        tgt = (
            None
            if target_coordinates is None
            else _real_float_array(target_coordinates, "target_coordinates")
        )
        ef = (
            None
            if edge_features is None
            else _real_float_array(edge_features, "edge_features")
        )
        freqs = (
            None
            if fiber_frequencies is None
            else _real_float_array(fiber_frequencies, "fiber_frequencies")
        )

        if src is not None and src.ndim != 2:
            raise ValueError(
                "source_coordinates must have shape (num_edges, coord_dim); "
                f"got {src.shape!r}."
            )
        if tgt is not None and tgt.ndim != 2:
            raise ValueError(
                "target_coordinates must have shape (num_edges, coord_dim); "
                f"got {tgt.shape!r}."
            )
        if src is not None and tgt is not None and src.shape != tgt.shape:
            raise ValueError(
                f"source_coordinates {src.shape!r} and target_coordinates "
                f"{tgt.shape!r} must share the same shape."
            )
        if ef is not None and ef.ndim != 2:
            raise ValueError(
                "edge_features must have shape (num_edges, feature_dim); "
                f"got {ef.shape!r}."
            )
        edge_count = (
            src.shape[0]
            if src is not None
            else (tgt.shape[0] if tgt is not None else None)
        )
        if ef is not None and edge_count is not None and ef.shape[0] != edge_count:
            raise ValueError(
                f"edge_features edge count ({ef.shape[0]}) must match coordinate "
                f"edge count ({edge_count})."
            )
        if freqs is not None and freqs.ndim != 1:
            raise ValueError(
                "fiber_frequencies must have shape (num_free_modes,); "
                f"got {freqs.shape!r}."
            )

        self.source_coordinates = src
        self.target_coordinates = tgt
        self.edge_features = ef
        self.fiber_frequencies = freqs


@final
class TransportOrthogonalityEvidence(StrictModule, NonTrainableState):
    """Numerical orthogonality and determinant diagnostics for one edge transport.

    ``min_determinant`` and ``max_determinant`` report signed determinants for real
    square edge blocks, determinant moduli ``|det(P_e)|`` for complex square blocks,
    ``1.0`` for empty square edge sets, and ``nan`` for rectangular blocks.
    """

    __strict_contract__ = True

    max_orthogonality_defect: Float[Scalar] = fixed_field()
    min_determinant: Float[Scalar] = fixed_field()
    max_determinant: Float[Scalar] = fixed_field()
    valid: Bool[Scalar] = fixed_field()
    is_unitary_claimed: bool = eqx.field(static=True)
    is_complex: bool = eqx.field(static=True)


def _block_orthogonality_metrics(blocks: Array, /) -> tuple[Array, Array, Array, Array]:
    """Compute ``(defect, min_det, max_det, finite_det)`` on nonempty ``(E, d_t, d_s)``."""
    is_complex = bool(jnp.issubdtype(blocks.dtype, jnp.complexfloating))
    real_dt = _real_dtype_of(blocks.dtype)
    _, d_t, d_s = blocks.shape
    left_gram = ein.contract("eoi,eoj->eij", jnp.conj(blocks), blocks)
    eye_s = jnp.eye(d_s, dtype=left_gram.dtype)[None, :, :]
    defect = jnp.max(jnp.abs(left_gram - eye_s)).astype(real_dt)
    if d_t == d_s:
        right_gram = ein.contract("eio,ejo->eij", blocks, jnp.conj(blocks))
        right_defect = jnp.max(jnp.abs(right_gram - eye_s)).astype(real_dt)
        defect = jnp.maximum(defect, right_defect)
        # Batched diagnostic determinant on small materialized (E, d, d) blocks for
        # orientation and unitarity evidence (not an inverse or linear solve).
        raw_dets = jnp.linalg.det(blocks)
        det_values = (
            jnp.abs(raw_dets).astype(real_dt) if is_complex else raw_dets.astype(real_dt)
        )
        min_det = jnp.min(det_values)
        max_det = jnp.max(det_values)
        finite_det = jnp.isfinite(min_det) & jnp.isfinite(max_det)
        return defect, min_det, max_det, finite_det
    nan_val = jnp.asarray(math.nan, dtype=real_dt)
    return defect, nan_val, nan_val, jnp.asarray(True, dtype=jnp.bool_)


class AbstractEdgeTransport(StrictModule):
    """Matrix-free per-edge fiber transport operator on a sheaf or Hilbert bundle.

    Every transport maps edge-aligned fiber payloads of shape ``(E, d_s, *payload)``
    to ``(E, d_t, *payload)``, where axis ``0`` indexes directed edges, axis ``1``
    indexes fiber coordinates, and axes ``2:`` carry arbitrary trailing payload or
    channel dimensions preserved unchanged. Leading batch axes are handled by
    ``jax.vmap`` at the caller.
    """

    num_edges: eqx.AbstractVar[int | None]
    source_fiber_dim: eqx.AbstractVar[int | None]
    target_fiber_dim: eqx.AbstractVar[int | None]
    is_unitary: eqx.AbstractVar[bool]
    is_inductive: eqx.AbstractVar[bool]
    supports_modal_fast_path: eqx.AbstractVar[bool]

    def _produces_complex_output(self) -> bool:
        return False

    @abstractmethod
    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        """Apply edge transports to ``(E, d_s, *payload)`` values."""
        raise NotImplementedError

    @abstractmethod
    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        """Apply Hermitian-adjoint transports to ``(E, d_t, *payload)`` values."""
        raise NotImplementedError

    def apply_source_restriction(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        """Apply source endpoint restriction ``F_{u <= e}`` (identity by default)."""
        del context
        return _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )

    def apply_source_restriction_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        """Apply adjoint source restriction ``F_{u <= e}^H`` (identity by default)."""
        del context
        return _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )

    def apply_target_restriction(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        """Apply target endpoint restriction ``F_{v <= e}`` (``apply`` by default)."""
        return self.apply(values, context=context)

    def apply_target_restriction_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        """Apply adjoint target restriction ``F_{v <= e}^H`` (``apply_adjoint`` by default)."""
        return self.apply_adjoint(values, context=context)

    def apply_modal(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        """Apply diagonal spectral multipliers directly to ``rfft`` modal payloads."""
        del modal_values, context, fiber_dim
        raise NotImplementedError(
            f"{type(self).__name__} does not support a modal fast path."
        )

    def apply_modal_adjoint(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        """Apply conjugate spectral multipliers directly to ``rfft`` modal payloads."""
        del modal_values, context, fiber_dim
        raise NotImplementedError(
            f"{type(self).__name__} does not support a modal fast path."
        )

    def as_dense_blocks(
        self,
        /,
        *,
        num_edges: int | None = None,
        fiber_dim: int | None = None,
        dtype: DTypeLike | None = None,
        context: EdgeTransportContext | None = None,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> Array:
        """Materialize explicit per-edge matrices ``(E, d_t, d_s)`` within ``max_bytes``."""
        resolved_edges, resolved_source, resolved_target, probe_dtype = (
            _resolve_dense_block_layout(
                self,
                num_edges=num_edges,
                fiber_dim=fiber_dim,
                dtype=dtype,
                context=context,
                max_bytes=max_bytes,
            )
        )
        if resolved_edges == 0:
            out_dtype = (
                _complex_dtype_of(_real_dtype_of(probe_dtype))
                if self._produces_complex_output()
                else probe_dtype
            )
            return jnp.zeros((0, resolved_target, resolved_source), dtype=out_dtype)
        eye_blocks = jnp.broadcast_to(
            jnp.eye(resolved_source, dtype=probe_dtype)[None, :, :],
            (resolved_edges, resolved_source, resolved_source),
        )
        return self.apply(eye_blocks, context=context)

    def orthogonality_evidence(
        self,
        /,
        *,
        num_edges: int | None = None,
        fiber_dim: int | None = None,
        context: EdgeTransportContext | None = None,
        tolerance: float = 1e-6,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> TransportOrthogonalityEvidence:
        """Measure ``||P^H P - I||_inf`` and determinant bounds on materialized blocks."""
        tol = _require_nonnegative_float(tolerance, "tolerance")
        blocks = self.as_dense_blocks(
            num_edges=num_edges,
            fiber_dim=fiber_dim,
            context=context,
            max_bytes=max_bytes,
        )
        is_complex = bool(jnp.issubdtype(blocks.dtype, jnp.complexfloating))
        real_dt = _real_dtype_of(blocks.dtype)
        num_edge_blocks, d_t, d_s = blocks.shape
        is_square = d_t == d_s

        if num_edge_blocks == 0:
            zero = jnp.asarray(0.0, dtype=real_dt)
            det_fill = jnp.asarray(1.0 if is_square else math.nan, dtype=real_dt)
            return TransportOrthogonalityEvidence(
                max_orthogonality_defect=zero,
                min_determinant=det_fill,
                max_determinant=det_fill,
                valid=jnp.asarray(True, dtype=jnp.bool_),
                is_unitary_claimed=self.is_unitary,
                is_complex=is_complex,
            )

        defect, min_det, max_det, finite_det = _block_orthogonality_metrics(blocks)
        tol_arr = jnp.asarray(tol, dtype=real_dt)
        valid = jnp.isfinite(defect) & (defect <= tol_arr) & finite_det
        return TransportOrthogonalityEvidence(
            max_orthogonality_defect=defect,
            min_determinant=min_det,
            max_determinant=max_det,
            valid=valid,
            is_unitary_claimed=self.is_unitary,
            is_complex=is_complex,
        )


@final
class IdentityEdgeTransport(AbstractEdgeTransport, NonTrainableState):
    """Trivial identity edge transport ``P_e = I``."""

    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        /,
        *,
        num_edges: int | None = None,
        fiber_dim: int | None = None,
    ) -> None:
        self.num_edges = (
            None if num_edges is None else nonnegative_integer(num_edges, "num_edges")
        )
        resolved_fiber = (
            None if fiber_dim is None else positive_integer(fiber_dim, "fiber_dim")
        )
        self.source_fiber_dim = resolved_fiber
        self.target_fiber_dim = resolved_fiber
        self.is_unitary = True
        self.is_inductive = True
        self.supports_modal_fast_path = True

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        return _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        return _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.target_fiber_dim,
        )

    def apply_modal(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        del context
        expected_fiber = (
            positive_integer(fiber_dim, "fiber_dim")
            if fiber_dim is not None
            else self.source_fiber_dim
        )
        if (
            fiber_dim is not None
            and self.source_fiber_dim is not None
            and expected_fiber != self.source_fiber_dim
        ):
            raise ValueError(
                f"fiber_dim ({expected_fiber}) does not match "
                f"source_fiber_dim ({self.source_fiber_dim})."
            )
        expected_modes = None if expected_fiber is None else expected_fiber // 2 + 1
        return _as_modal_values(
            modal_values,
            expected_edges=self.num_edges,
            expected_modes=expected_modes,
        )

    def apply_modal_adjoint(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        return self.apply_modal(modal_values, context=context, fiber_dim=fiber_dim)


@final
class DelayEdgeTransport(AbstractEdgeTransport, ParameterOwner):
    """Orthogonal fractional circular-delay transport parameterized by per-edge lags."""

    lags: Array = parameter_field()
    fiber_dim: int | None = eqx.field(static=True)
    period: float = eqx.field(static=True)
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        lags: ArrayLike,
        /,
        *,
        fiber_dim: int | None = None,
        period: float = 1.0,
    ) -> None:
        lags_arr = _real_float_array(lags, "lags")
        if lags_arr.ndim != 1:
            raise ValueError(
                f"lags must have shape (num_edges,); got {lags_arr.shape!r}."
            )
        period_val = _require_positive_float(period, "period")
        resolved_fiber = (
            None if fiber_dim is None else positive_integer(fiber_dim, "fiber_dim")
        )
        self.lags = lags_arr
        self.fiber_dim = resolved_fiber
        self.period = period_val
        self.num_edges = lags_arr.shape[0]
        self.source_fiber_dim = resolved_fiber
        self.target_fiber_dim = resolved_fiber
        self.is_unitary = True
        self.is_inductive = False
        self.supports_modal_fast_path = True

    def _resolve_modal_fiber_dim(self, num_modes: int, fiber_dim: int | None, /) -> int:
        if fiber_dim is not None:
            resolved = positive_integer(fiber_dim, "fiber_dim")
            if self.fiber_dim is not None and resolved != self.fiber_dim:
                raise ValueError(
                    f"fiber_dim ({resolved}) does not match self.fiber_dim "
                    f"({self.fiber_dim})."
                )
        elif self.fiber_dim is not None:
            resolved = self.fiber_dim
        elif num_modes == 1:
            resolved = 1
        else:
            raise ValueError(
                "Explicit fiber_dim is required for modal application when transport "
                "fiber_dim is unset and num_modes > 1."
            )
        expected_modes = resolved // 2 + 1
        if num_modes != expected_modes:
            raise ValueError(
                f"modal_values mode count ({num_modes}) does not match fiber_dim "
                f"({resolved}, expected {expected_modes} rfft modes)."
            )
        return resolved

    def apply_modal(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        del context
        modal = _as_modal_values(
            modal_values,
            expected_edges=self.num_edges,
            expected_modes=None,
        )
        resolved_fiber = self._resolve_modal_fiber_dim(modal.shape[1], fiber_dim)
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.lags.dtype, modal.dtype))
        )
        spectrum = _delay_rfft_spectrum(self.lags, resolved_fiber, self.period, real_dt)
        return _apply_modal_spectrum(modal, spectrum, adjoint=False)

    def apply_modal_adjoint(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        del context
        modal = _as_modal_values(
            modal_values,
            expected_edges=self.num_edges,
            expected_modes=None,
        )
        resolved_fiber = self._resolve_modal_fiber_dim(modal.shape[1], fiber_dim)
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.lags.dtype, modal.dtype))
        )
        spectrum = _delay_rfft_spectrum(self.lags, resolved_fiber, self.period, real_dt)
        return _apply_modal_spectrum(modal, spectrum, adjoint=True)

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.fiber_dim,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.lags.dtype, vals.dtype))
        )
        spectrum = _delay_rfft_spectrum(self.lags, vals.shape[1], self.period, real_dt)
        return _apply_rfft_spectrum(vals, spectrum, vals.shape[1], adjoint=False)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.fiber_dim,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.lags.dtype, vals.dtype))
        )
        spectrum = _delay_rfft_spectrum(self.lags, vals.shape[1], self.period, real_dt)
        return _apply_rfft_spectrum(vals, spectrum, vals.shape[1], adjoint=True)


@final
class CirculantOrthogonalTransport(AbstractEdgeTransport, ParameterOwner):
    """Matrix-free orthogonal circulant edge transport in ``SO(d)`` via ``rfft``."""

    phases: Array = parameter_field()
    band_assignment: Array | None = fixed_field()
    fiber_dim: int = eqx.field(static=True)
    num_bands: int | None = eqx.field(static=True)
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        phases: ArrayLike,
        /,
        *,
        fiber_dim: int,
        num_bands: int | None = None,
        band_assignment: ArrayLike | None = None,
    ) -> None:
        resolved_fiber = positive_integer(fiber_dim, "fiber_dim")
        if resolved_fiber < 3:
            raise ValueError(
                "CirculantOrthogonalTransport requires fiber_dim >= 3; "
                f"got {resolved_fiber}."
            )
        phases_arr = _real_float_array(phases, "phases")
        if phases_arr.ndim != 2:
            raise ValueError(
                "phases must have shape (num_edges, num_phase_params); "
                f"got {phases_arr.shape!r}."
            )
        num_free = (resolved_fiber - 1) // 2
        resolved_bands, assignment = _resolve_circulant_bands(
            num_free,
            phases_arr.shape[1],
            num_bands=num_bands,
            band_assignment=band_assignment,
        )
        self.phases = phases_arr
        self.band_assignment = assignment
        self.fiber_dim = resolved_fiber
        self.num_bands = resolved_bands
        self.num_edges = phases_arr.shape[0]
        self.source_fiber_dim = resolved_fiber
        self.target_fiber_dim = resolved_fiber
        self.is_unitary = True
        self.is_inductive = False
        self.supports_modal_fast_path = True

    def apply_modal(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        del context
        if fiber_dim is not None:
            resolved = positive_integer(fiber_dim, "fiber_dim")
            if resolved != self.fiber_dim:
                raise ValueError(
                    f"fiber_dim ({resolved}) does not match self.fiber_dim "
                    f"({self.fiber_dim})."
                )
        modal = _as_modal_values(
            modal_values,
            expected_edges=self.num_edges,
            expected_modes=self.fiber_dim // 2 + 1,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.phases.dtype, modal.dtype))
        )
        spectrum = _circulant_rfft_spectrum(
            self.phases, self.band_assignment, self.fiber_dim, real_dt
        )
        return _apply_modal_spectrum(modal, spectrum, adjoint=False)

    def apply_modal_adjoint(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        del context
        if fiber_dim is not None:
            resolved = positive_integer(fiber_dim, "fiber_dim")
            if resolved != self.fiber_dim:
                raise ValueError(
                    f"fiber_dim ({resolved}) does not match self.fiber_dim "
                    f"({self.fiber_dim})."
                )
        modal = _as_modal_values(
            modal_values,
            expected_edges=self.num_edges,
            expected_modes=self.fiber_dim // 2 + 1,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.phases.dtype, modal.dtype))
        )
        spectrum = _circulant_rfft_spectrum(
            self.phases, self.band_assignment, self.fiber_dim, real_dt
        )
        return _apply_modal_spectrum(modal, spectrum, adjoint=True)

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.fiber_dim,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.phases.dtype, vals.dtype))
        )
        spectrum = _circulant_rfft_spectrum(
            self.phases, self.band_assignment, self.fiber_dim, real_dt
        )
        return _apply_rfft_spectrum(vals, spectrum, self.fiber_dim, adjoint=False)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.fiber_dim,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.phases.dtype, vals.dtype))
        )
        spectrum = _circulant_rfft_spectrum(
            self.phases, self.band_assignment, self.fiber_dim, real_dt
        )
        return _apply_rfft_spectrum(vals, spectrum, self.fiber_dim, adjoint=True)


def project_to_circulant_orthogonal(
    targets: ArrayLike,
    /,
    *,
    num_bands: int | None = None,
    band_assignment: ArrayLike | None = None,
) -> tuple[Array, Array | None, Array]:
    """Analytically project real square matrices onto circulant ``SO(d)`` transports.

    Minimizes the Frobenius error ``||C(phases) - T||_F`` over circulant orthogonal
    operators with pinned ``+1`` DC and (when ``d`` is even) Nyquist eigenvalues by
    averaging wrapped diagonals, projecting onto the ``rfft`` eigenbasis, and taking
    exact per-mode or band-aggregated circular means.

    Returns ``(phases, band_assignment, residuals)`` where ``residuals`` holds the
    per-matrix Frobenius distance ``||C(phases) - targets||_F``.
    """
    target_arr = _real_float_array(targets, "targets")
    if target_arr.ndim < 2 or target_arr.shape[-2] != target_arr.shape[-1]:
        raise ValueError(
            "targets must have square trailing axes (..., d, d); "
            f"got {target_arr.shape!r}."
        )
    fiber_dim = target_arr.shape[-1]
    if fiber_dim < 3:
        raise ValueError(
            "project_to_circulant_orthogonal requires fiber dimension d >= 3; "
            f"got {fiber_dim}."
        )

    num_free = (fiber_dim - 1) // 2
    resolved_bands, assignment = _resolve_circulant_bands(
        num_free,
        None,
        num_bands=num_bands,
        band_assignment=band_assignment,
    )

    real_dt = target_arr.dtype
    batch_shape = target_arr.shape[:-2]
    idx = jnp.arange(fiber_dim, dtype=jnp.int32)
    # Entry (i, k) selects column (i - k) mod d so averaging over i computes
    # c_k = (1 / d) * sum_i T[..., i, (i - k) % d], the first column of the
    # Frobenius-nearest circulant matrix to T.
    wrapped_offsets = (idx[:, None] - idx[None, :]) % fiber_dim
    circ_first_col = jnp.mean(target_arr[..., idx[:, None], wrapped_offsets], axis=-2)
    spec = jnp.fft.rfft(circ_first_col, axis=-1)
    free_spec = spec[..., 1 : 1 + num_free]

    if assignment is None or resolved_bands is None:
        phases = jnp.arctan2(free_spec.imag, free_spec.real).astype(real_dt)
        expanded_phases = phases
    else:
        band_ids = jnp.arange(resolved_bands, dtype=jnp.int32)
        band_mask = (band_ids[:, None] == assignment[None, :]).astype(real_dt)
        band_real = ein.contract("bm,...m->...b", band_mask, free_spec.real)
        band_imag = ein.contract("bm,...m->...b", band_mask, free_spec.imag)
        phases = jnp.arctan2(band_imag, band_real).astype(real_dt)
        expanded_phases = phases[..., assignment]

    free_unit = _unit_complex_phase(expanded_phases)
    ones = jnp.ones((*batch_shape, 1), dtype=free_unit.dtype)
    if fiber_dim % 2 == 0:
        proj_spec = jnp.concatenate((ones, free_unit, ones), axis=-1)
    else:
        proj_spec = jnp.concatenate((ones, free_unit), axis=-1)

    proj_first_col = jnp.fft.irfft(proj_spec, n=fiber_dim, axis=-1).astype(real_dt)
    proj_dense = proj_first_col[..., wrapped_offsets]
    diff = proj_dense - target_arr
    residuals = jnp.sqrt(jnp.sum(jnp.square(diff), axis=(-2, -1))).astype(real_dt)
    return phases, assignment, residuals


@final
class DiagonalEdgeTransport(AbstractEdgeTransport, ParameterOwner):
    """Per-edge diagonal fiber transport (arbitrary weights or unitary phases)."""

    weights: Array = parameter_field()
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        weights: ArrayLike,
        /,
        *,
        unitary: bool = False,
    ) -> None:
        if not isinstance(unitary, bool):
            raise TypeError("unitary must be a bool.")
        weights_arr = (
            _real_float_array(weights, "weights")
            if unitary
            else _inexact_array(weights, "weights")
        )
        if weights_arr.ndim != 2 or weights_arr.shape[1] < 1:
            raise ValueError(
                "weights must have shape (num_edges, fiber_dim) with fiber_dim >= 1; "
                f"got {weights_arr.shape!r}."
            )
        self.weights = weights_arr
        self.num_edges = weights_arr.shape[0]
        self.source_fiber_dim = weights_arr.shape[1]
        self.target_fiber_dim = weights_arr.shape[1]
        self.is_unitary = unitary
        self.is_inductive = False
        self.supports_modal_fast_path = False

    def _produces_complex_output(self) -> bool:
        return self.is_unitary or bool(
            jnp.issubdtype(self.weights.dtype, jnp.complexfloating)
        )

    def _apply_impl(self, values: ArrayLike, /, *, adjoint: bool) -> Array:
        num_edges, fiber_dim = self.weights.shape
        vals = _as_edge_fiber_values(
            values,
            expected_edges=num_edges,
            expected_fiber=fiber_dim,
        )
        trailing = (1,) * (vals.ndim - 2)
        if self.is_unitary:
            real_dt = _real_dtype_of(
                canonical_dtype(join_precision_dtype(self.weights.dtype, vals.dtype))
            )
            complex_dt = _complex_dtype_of(real_dt)
            angles = (
                -self.weights.astype(real_dt) if adjoint else self.weights.astype(real_dt)
            )
            multipliers = _unit_complex_phase(angles).reshape(
                (num_edges, fiber_dim, *trailing)
            )
            return multipliers * vals.astype(complex_dt)

        out_dtype = canonical_dtype(join_precision_dtype(self.weights.dtype, vals.dtype))
        if jnp.issubdtype(self.weights.dtype, jnp.floating) and jnp.issubdtype(
            out_dtype, jnp.complexfloating
        ):
            real_dt = _real_dtype_of(out_dtype)
            multipliers_r = self.weights.astype(real_dt).reshape(
                (num_edges, fiber_dim, *trailing)
            )
            return jax.lax.complex(
                multipliers_r * vals.real.astype(real_dt),
                multipliers_r * vals.imag.astype(real_dt),
            )

        multipliers = self.weights.astype(out_dtype)
        if adjoint and jnp.issubdtype(out_dtype, jnp.complexfloating):
            multipliers = jnp.conj(multipliers)
        return multipliers.reshape((num_edges, fiber_dim, *trailing)) * vals.astype(
            out_dtype
        )

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        return self._apply_impl(values, adjoint=False)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        return self._apply_impl(values, adjoint=True)


@final
class LowRankCayleyTransport(AbstractEdgeTransport, ParameterOwner):
    """Matrix-free orthogonal transport via Woodbury low-rank Cayley transform."""

    left_factors: Array = parameter_field()
    right_factors: Array = parameter_field()
    rank: int = eqx.field(static=True)
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        left_factors: ArrayLike,
        right_factors: ArrayLike,
        /,
    ) -> None:
        left = _real_float_array(left_factors, "left_factors")
        right = _real_float_array(right_factors, "right_factors")
        if left.ndim != 3 or right.ndim != 3:
            raise ValueError(
                "left_factors and right_factors must have shape "
                "(num_edges, fiber_dim, rank); "
                f"got {left.shape!r} and {right.shape!r}."
            )
        if left.shape != right.shape:
            raise ValueError(
                f"left_factors {left.shape!r} and right_factors {right.shape!r} "
                "must have matching shapes."
            )
        if left.shape[1] < 1 or left.shape[2] < 1:
            raise ValueError(
                "LowRankCayleyTransport requires fiber_dim >= 1 and rank >= 1; "
                f"got shape {left.shape!r}."
            )
        param_dtype = canonical_dtype(join_precision_dtype(left.dtype, right.dtype))
        self.left_factors = left.astype(param_dtype)
        self.right_factors = right.astype(param_dtype)
        self.rank = left.shape[2]
        self.num_edges = left.shape[0]
        self.source_fiber_dim = left.shape[1]
        self.target_fiber_dim = left.shape[1]
        self.is_unitary = True
        self.is_inductive = False
        self.supports_modal_fast_path = False

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )
        return _apply_low_rank_cayley(
            self.left_factors, self.right_factors, vals, adjoint=False
        )

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.target_fiber_dim,
        )
        return _apply_low_rank_cayley(
            self.left_factors, self.right_factors, vals, adjoint=True
        )


@final
class DenseOrthogonalTransport(AbstractEdgeTransport, ParameterOwner):
    """Unconstrained Lie-algebra edge transport in ``SO(d)``, ``O(d)``, or ``U(d)``."""

    raw_coordinates: Array = parameter_field()
    transform: OrthogonalTransform = eqx.field(static=True)
    complex_unitary: bool = eqx.field(static=True)
    fiber_dim: int = eqx.field(static=True)
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        raw_coordinates: ArrayLike,
        /,
        *,
        fiber_dim: int | None = None,
        parameterization: OrthogonalParameterization = "cayley",
        reflect_first_axis: bool = False,
        complex_unitary: bool = False,
        transform: OrthogonalTransform | None = None,
    ) -> None:
        if not isinstance(complex_unitary, bool):
            raise TypeError("complex_unitary must be a bool.")
        raw = _real_float_array(raw_coordinates, "raw_coordinates")
        if raw.ndim != 2:
            raise ValueError(
                "raw_coordinates must have shape (num_edges, num_coords); "
                f"got {raw.shape!r}."
            )
        if complex_unitary:
            inferred_dim = _square_dimension(
                raw.shape[1], "DenseOrthogonalTransport(complex_unitary=True)"
            )
        else:
            inferred_dim = _strict_packed_dimension(
                raw.shape[1], "DenseOrthogonalTransport"
            )
        if fiber_dim is not None:
            resolved_dim = positive_integer(fiber_dim, "fiber_dim")
            if resolved_dim != inferred_dim:
                raise ValueError(
                    f"fiber_dim ({resolved_dim}) disagrees with dimension "
                    f"({inferred_dim}) implied by raw_coordinates shape {raw.shape!r}."
                )
        else:
            resolved_dim = inferred_dim

        parsed_param = parse(
            parameterization, OrthogonalParameterization, "parameterization"
        )
        if not isinstance(reflect_first_axis, bool):
            raise TypeError("reflect_first_axis must be a bool.")
        if transform is None:
            resolved_transform = OrthogonalTransform(
                parameterization=parsed_param,
                reflect_first_axis=reflect_first_axis,
            )
        else:
            if not isinstance(transform, OrthogonalTransform):
                raise TypeError("transform must be an OrthogonalTransform or None.")
            if parsed_param != "cayley" or reflect_first_axis:
                raise ValueError(
                    "Cannot specify both `transform` and non-default "
                    "`parameterization` or `reflect_first_axis`."
                )
            resolved_transform = transform

        self.raw_coordinates = raw
        self.transform = resolved_transform
        self.complex_unitary = complex_unitary
        self.fiber_dim = resolved_dim
        self.num_edges = raw.shape[0]
        self.source_fiber_dim = resolved_dim
        self.target_fiber_dim = resolved_dim
        self.is_unitary = True
        self.is_inductive = False
        self.supports_modal_fast_path = False

    def _produces_complex_output(self) -> bool:
        return self.complex_unitary

    def _edge_matrices(self, real_dtype: np.dtype, /) -> Array:
        raw = self.raw_coordinates.astype(real_dtype)
        if not self.complex_unitary:
            return self.transform(raw)
        complex_dt = _complex_dtype_of(real_dtype)
        num_edges = raw.shape[0]
        if num_edges == 0:
            return jnp.zeros(
                (0, self.fiber_dim, self.fiber_dim),
                dtype=complex_dt,
            )
        square = raw.reshape((num_edges, self.fiber_dim, self.fiber_dim))
        transpose = jnp.swapaxes(square, -1, -2)
        half = jnp.asarray(0.5, dtype=real_dtype)
        # Map real M -> skew-Hermitian A = -0.5(M - M^T) + i * 0.5(M + M^T) in u(d).
        skew_hermitian = jax.lax.complex(
            -half * (square - transpose),
            half * (square + transpose),
        )
        match self.transform.parameterization:
            case "cayley":
                half_c = jnp.asarray(0.5, dtype=complex_dt)
                eye = jnp.broadcast_to(
                    jnp.eye(self.fiber_dim, dtype=complex_dt)[None, :, :],
                    skew_hermitian.shape,
                )
                # Skew-Hermitian A makes I - 0.5 A unconditionally nonsingular (sigma_min >= 1).
                factorization = prepare_local_block_factorization(
                    eye - half_c * skew_hermitian,
                    relative_pivot_tolerance=0.0,
                )
                solve_result = solve_local_blocks_detailed(
                    factorization,
                    eye + half_c * skew_hermitian,
                )
                unitary = eqx.error_if(
                    solve_result.value,
                    jnp.any(solve_result.failed_blocks),
                    "DenseOrthogonalTransport complex Cayley linear solve failed.",
                )
            case "exponential":
                # Batched dense Lie-group exponential exp: u(d) -> U(d) on small per-edge
                # (E, d, d) fiber blocks where explicit dense matrices are requested.
                unitary = jspla.expm(skew_hermitian)
            case _:
                assert_never(self.transform.parameterization)
        if self.transform.reflect_first_axis:
            neg_one = jnp.asarray(-1.0, dtype=complex_dt)
            unitary = unitary.at[..., 0, :].multiply(neg_one)
        return unitary

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.raw_coordinates.dtype, vals.dtype))
        )
        matrices = self._edge_matrices(real_dt)
        return _contract_edge_matrices(matrices, vals, adjoint=False)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.target_fiber_dim,
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self.raw_coordinates.dtype, vals.dtype))
        )
        matrices = self._edge_matrices(real_dt)
        return _contract_edge_matrices(matrices, vals, adjoint=True)


@final
class FixedMatrixEdgeTransport(AbstractEdgeTransport, NonTrainableState):
    """Non-trainable explicit per-edge matrix transport ``(E, d_t, d_s)``."""

    matrices: Array = fixed_field()
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        matrices: ArrayLike,
        /,
        *,
        is_unitary: bool = False,
        verify_unitary: bool = True,
        tolerance: float = 1e-5,
    ) -> None:
        if not isinstance(is_unitary, bool):
            raise TypeError("is_unitary must be a bool.")
        if not isinstance(verify_unitary, bool):
            raise TypeError("verify_unitary must be a bool.")
        tol = _require_nonnegative_float(tolerance, "tolerance")
        mats = _inexact_array(matrices, "matrices")
        if mats.ndim != 3 or mats.shape[1] < 1 or mats.shape[2] < 1:
            raise ValueError(
                "matrices must have shape (num_edges, target_fiber_dim, source_fiber_dim) "
                f"with positive fiber dimensions; got {mats.shape!r}."
            )
        if is_unitary:
            if mats.shape[1] != mats.shape[2]:
                raise ValueError(
                    "Unitary FixedMatrixEdgeTransport requires square matrices; "
                    f"got shape {mats.shape!r}."
                )
            if verify_unitary and mats.shape[0] > 0:
                real_dt = _real_dtype_of(mats.dtype)
                gram = ein.contract("eoi,eoj->eij", jnp.conj(mats), mats)
                eye = jnp.eye(mats.shape[2], dtype=gram.dtype)[None, :, :]
                defect = jnp.max(jnp.abs(gram - eye)).astype(real_dt)
                invalid = (~jnp.isfinite(defect)) | (
                    defect > jnp.asarray(tol, dtype=real_dt)
                )
                if isinstance(mats, jcore.Tracer):
                    mats = eqx.error_if(
                        mats,
                        invalid,
                        "FixedMatrixEdgeTransport(is_unitary=True) received non-unitary matrices.",
                    )
                elif bool(invalid):
                    raise ValueError(
                        "FixedMatrixEdgeTransport(is_unitary=True) matrices violate "
                        f"unitarity: max |M^H M - I| = {float(defect):.3e} > {tol:.3e}."
                    )

        self.matrices = mats
        self.num_edges = mats.shape[0]
        self.source_fiber_dim = mats.shape[2]
        self.target_fiber_dim = mats.shape[1]
        self.is_unitary = is_unitary
        self.is_inductive = False
        self.supports_modal_fast_path = False

    def _produces_complex_output(self) -> bool:
        return bool(jnp.issubdtype(self.matrices.dtype, jnp.complexfloating))

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )
        return _contract_edge_matrices(self.matrices, vals, adjoint=False)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.target_fiber_dim,
        )
        return _contract_edge_matrices(self.matrices, vals, adjoint=True)


@final
class GeneralRestrictionTransport(AbstractEdgeTransport, ParameterOwner):
    """Trainable cellular-sheaf endpoint restrictions ``F_{u <= e}, F_{v <= e}``."""

    source_maps: Array = parameter_field()
    target_maps: Array = parameter_field()
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        source_maps: ArrayLike,
        target_maps: ArrayLike,
        /,
    ) -> None:
        src = _inexact_array(source_maps, "source_maps")
        tgt = _inexact_array(target_maps, "target_maps")
        if src.ndim != 3 or tgt.ndim != 3:
            raise ValueError(
                "source_maps and target_maps must have shape "
                "(num_edges, edge_fiber_dim, vertex_fiber_dim); "
                f"got {src.shape!r} and {tgt.shape!r}."
            )
        if src.shape != tgt.shape:
            raise ValueError(
                f"source_maps {src.shape!r} and target_maps {tgt.shape!r} "
                "must have matching shapes."
            )
        if src.shape[1] < 1 or src.shape[2] < 1:
            raise ValueError(
                "GeneralRestrictionTransport requires positive edge and vertex "
                f"fiber dimensions; got shape {src.shape!r}."
            )
        param_dtype = canonical_dtype(join_precision_dtype(src.dtype, tgt.dtype))
        self.source_maps = src.astype(param_dtype)
        self.target_maps = tgt.astype(param_dtype)
        self.num_edges = src.shape[0]
        self.source_fiber_dim = src.shape[2]
        self.target_fiber_dim = src.shape[1]
        self.is_unitary = False
        self.is_inductive = False
        self.supports_modal_fast_path = False

    def _produces_complex_output(self) -> bool:
        return bool(jnp.issubdtype(self.target_maps.dtype, jnp.complexfloating))

    def apply_source_restriction(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )
        return _contract_edge_matrices(self.source_maps, vals, adjoint=False)

    def apply_source_restriction_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.target_fiber_dim,
        )
        return _contract_edge_matrices(self.source_maps, vals, adjoint=True)

    def apply_target_restriction(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.source_fiber_dim,
        )
        return _contract_edge_matrices(self.target_maps, vals, adjoint=False)

    def apply_target_restriction_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        del context
        vals = _as_edge_fiber_values(
            values,
            expected_edges=self.num_edges,
            expected_fiber=self.target_fiber_dim,
        )
        return _contract_edge_matrices(self.target_maps, vals, adjoint=True)

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        return self.apply_target_restriction(values, context=context)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        return self.apply_target_restriction_adjoint(values, context=context)

    def orthogonality_evidence(
        self,
        /,
        *,
        num_edges: int | None = None,
        fiber_dim: int | None = None,
        context: EdgeTransportContext | None = None,
        tolerance: float = 1e-6,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> TransportOrthogonalityEvidence:
        """Measure orthogonality defect and determinant bounds across both endpoint maps."""
        tol = _require_nonnegative_float(tolerance, "tolerance")
        resolved_edges, d_s, d_t, _ = _resolve_dense_block_layout(
            self,
            num_edges=num_edges,
            fiber_dim=fiber_dim,
            dtype=None,
            context=context,
            max_bytes=max_bytes,
        )
        is_complex = bool(jnp.issubdtype(self.source_maps.dtype, jnp.complexfloating))
        real_dt = _real_dtype_of(self.source_maps.dtype)
        is_square = d_t == d_s
        if resolved_edges == 0:
            zero = jnp.asarray(0.0, dtype=real_dt)
            det_fill = jnp.asarray(1.0 if is_square else math.nan, dtype=real_dt)
            return TransportOrthogonalityEvidence(
                max_orthogonality_defect=zero,
                min_determinant=det_fill,
                max_determinant=det_fill,
                valid=jnp.asarray(True, dtype=jnp.bool_),
                is_unitary_claimed=self.is_unitary,
                is_complex=is_complex,
            )
        src_defect, src_min, src_max, src_fin = _block_orthogonality_metrics(
            self.source_maps
        )
        tgt_defect, tgt_min, tgt_max, tgt_fin = _block_orthogonality_metrics(
            self.target_maps
        )
        defect = jnp.maximum(src_defect, tgt_defect)
        min_det = jnp.minimum(src_min, tgt_min)
        max_det = jnp.maximum(src_max, tgt_max)
        finite_det = src_fin & tgt_fin
        tol_arr = jnp.asarray(tol, dtype=real_dt)
        valid = jnp.isfinite(defect) & (defect <= tol_arr) & finite_det
        return TransportOrthogonalityEvidence(
            max_orthogonality_defect=defect,
            min_determinant=min_det,
            max_determinant=max_det,
            valid=valid,
            is_unitary_claimed=self.is_unitary,
            is_complex=is_complex,
        )


def _connection_mlp_dimensions(
    head: ContinuousConnectionHead,
    *,
    coord_dim: int,
    edge_feature_dim: int,
    fiber_dim: int | None,
    rank: int,
) -> tuple[int, int, int | None, bool]:
    base_in = 2 * coord_dim + edge_feature_dim
    match head:
        case "delay":
            resolved_fiber = (
                None if fiber_dim is None else positive_integer(fiber_dim, "fiber_dim")
            )
            return base_in, 1, resolved_fiber, True
        case "circulant":
            if fiber_dim is not None:
                resolved_fiber = positive_integer(fiber_dim, "fiber_dim")
                if resolved_fiber < 3:
                    raise ValueError(
                        "ContinuousConnectionTransport(head='circulant') requires "
                        f"fiber_dim >= 3 when fixed; got {resolved_fiber}."
                    )
            else:
                resolved_fiber = None
            return base_in + 1, 1, resolved_fiber, True
        case "low_rank_cayley":
            if fiber_dim is None:
                raise ValueError(
                    "ContinuousConnectionTransport(head='low_rank_cayley') requires "
                    "an explicit fiber_dim."
                )
            resolved_fiber = positive_integer(fiber_dim, "fiber_dim")
            return base_in, 2 * resolved_fiber * rank, resolved_fiber, False
        case "orthogonal":
            if fiber_dim is None:
                raise ValueError(
                    "ContinuousConnectionTransport(head='orthogonal') requires "
                    "an explicit fiber_dim."
                )
            resolved_fiber = positive_integer(fiber_dim, "fiber_dim")
            if resolved_fiber < 2:
                raise ValueError(
                    "ContinuousConnectionTransport(head='orthogonal') requires "
                    f"fiber_dim >= 2; got {resolved_fiber}."
                )
            packed = resolved_fiber * (resolved_fiber - 1) // 2
            return base_in, packed, resolved_fiber, False
        case _:
            assert_never(head)


@final
class ContinuousConnectionTransport(AbstractEdgeTransport, ParameterOwner):
    """Inductive neural connection 1-form generating antisymmetric unitary transports.

    Given endpoint coordinates ``(x_u, x_v)`` (and optional symmetric edge features),
    the connection strictly antisymmetrizes forward and reverse evaluations so that
    ``P(x, x) = I`` and ``P(x_v, x_u) = P(x_u, x_v)^H`` identically for every
    parameter setting and every evaluation graph.
    """

    mlp: MLP
    head: ContinuousConnectionHead = eqx.field(static=True)
    coord_dim: int = eqx.field(static=True)
    edge_feature_dim: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    period: float = eqx.field(static=True)
    transform: OrthogonalTransform | None = eqx.field(static=True)
    num_edges: int | None = eqx.field(static=True)
    source_fiber_dim: int | None = eqx.field(static=True)
    target_fiber_dim: int | None = eqx.field(static=True)
    is_unitary: bool = eqx.field(static=True)
    is_inductive: bool = eqx.field(static=True)
    supports_modal_fast_path: bool = eqx.field(static=True)

    def __init__(
        self,
        coord_dim: int,
        *,
        head: ContinuousConnectionHead = "circulant",
        fiber_dim: int | None = None,
        rank: int = 2,
        edge_feature_dim: int = 0,
        hidden_width: int = 32,
        depth: int = 2,
        period: float = 1.0,
        parameterization: OrthogonalParameterization = "cayley",
        dtype: DTypeLike | None = None,
        key: PRNGKey,
    ) -> None:
        parsed_head = parse(head, ContinuousConnectionHead, "head")
        parsed_key = parse(key, PRNGKey, "key")
        resolved_coord_dim = positive_integer(coord_dim, "coord_dim")
        resolved_ef_dim = nonnegative_integer(edge_feature_dim, "edge_feature_dim")
        resolved_rank = positive_integer(rank, "rank")
        resolved_width = positive_integer(hidden_width, "hidden_width")
        resolved_depth = nonnegative_integer(depth, "depth")
        resolved_period = _require_positive_float(period, "period")

        in_size, out_size, resolved_fiber, modal_fast_path = _connection_mlp_dimensions(
            parsed_head,
            coord_dim=resolved_coord_dim,
            edge_feature_dim=resolved_ef_dim,
            fiber_dim=fiber_dim,
            rank=resolved_rank,
        )
        resolved_transform = (
            OrthogonalTransform(
                parameterization=parameterization,
                reflect_first_axis=False,
            )
            if parsed_head == "orthogonal"
            else None
        )
        self.mlp = MLP(
            in_size=in_size,
            out_size=out_size,
            width_size=resolved_width,
            depth=resolved_depth,
            dtype=dtype,
            key=parsed_key,
        )
        self.head = parsed_head
        self.coord_dim = resolved_coord_dim
        self.edge_feature_dim = resolved_ef_dim
        self.rank = resolved_rank
        self.period = resolved_period
        self.transform = resolved_transform
        self.num_edges = None
        self.source_fiber_dim = resolved_fiber
        self.target_fiber_dim = resolved_fiber
        self.is_unitary = True
        self.is_inductive = True
        self.supports_modal_fast_path = modal_fast_path

    def _mlp_dtype(self) -> np.dtype:
        return self.mlp.layers[0].weight.dtype

    def _edge_feature_pairs(
        self,
        context: EdgeTransportContext | None,
        expected_edges: int,
        /,
    ) -> tuple[Array, Array, EdgeTransportContext]:
        if context is None:
            raise ValueError(
                "ContinuousConnectionTransport requires an EdgeTransportContext "
                "with source_coordinates and target_coordinates."
            )
        if not isinstance(context, EdgeTransportContext):
            raise TypeError("context must be an EdgeTransportContext.")
        if context.source_coordinates is None or context.target_coordinates is None:
            raise ValueError(
                "ContinuousConnectionTransport requires both source_coordinates "
                "and target_coordinates in context."
            )
        mlp_dt = self._mlp_dtype()
        src = context.source_coordinates.astype(mlp_dt)
        tgt = context.target_coordinates.astype(mlp_dt)
        expected_coord_shape = (expected_edges, self.coord_dim)
        if src.shape != expected_coord_shape or tgt.shape != expected_coord_shape:
            raise ValueError(
                f"context coordinates must have shape {expected_coord_shape!r}; "
                f"got source={src.shape!r}, target={tgt.shape!r}."
            )
        if self.edge_feature_dim > 0:
            if context.edge_features is None:
                raise ValueError(
                    f"context.edge_features is required with feature dimension "
                    f"{self.edge_feature_dim}."
                )
            ef = context.edge_features.astype(mlp_dt)
            expected_ef_shape = (expected_edges, self.edge_feature_dim)
            if ef.shape != expected_ef_shape:
                raise ValueError(
                    f"context.edge_features must have shape {expected_ef_shape!r}; "
                    f"got {ef.shape!r}."
                )
            return (
                jnp.concatenate((src, tgt, ef), axis=-1),
                jnp.concatenate((tgt, src, ef), axis=-1),
                context,
            )
        if context.edge_features is not None and context.edge_features.shape[1] != 0:
            raise ValueError(
                "context.edge_features was supplied, but edge_feature_dim is 0."
            )
        return (
            jnp.concatenate((src, tgt), axis=-1),
            jnp.concatenate((tgt, src), axis=-1),
            context,
        )

    def _predict_delay_lags(
        self,
        feat_fwd: Array,
        feat_rev: Array,
        real_dtype: np.dtype,
        /,
    ) -> Array:
        num_edges = feat_fwd.shape[0]
        if num_edges == 0:
            return jnp.zeros((0,), dtype=real_dtype)
        mlp_dt = self._mlp_dtype()
        half = jnp.asarray(0.5, dtype=mlp_dt)
        fwd = jax.vmap(self.mlp)(feat_fwd)[:, 0]
        rev = jax.vmap(self.mlp)(feat_rev)[:, 0]
        return (half * (fwd - rev)).astype(real_dtype)

    def _predict_circulant_phases(
        self,
        feat_fwd: Array,
        feat_rev: Array,
        fiber_dim: int,
        context: EdgeTransportContext,
        real_dtype: np.dtype,
        /,
    ) -> Array:
        if fiber_dim < 3:
            raise ValueError(
                "ContinuousConnectionTransport(head='circulant') requires "
                f"fiber_dim >= 3; got {fiber_dim}."
            )
        num_edges = feat_fwd.shape[0]
        num_free = (fiber_dim - 1) // 2
        if num_edges == 0:
            return jnp.zeros((0, num_free), dtype=real_dtype)
        mlp_dt = self._mlp_dtype()
        if context.fiber_frequencies is not None:
            if context.fiber_frequencies.shape != (num_free,):
                raise ValueError(
                    f"context.fiber_frequencies must have shape ({num_free},); "
                    f"got {context.fiber_frequencies.shape!r}."
                )
            freqs = context.fiber_frequencies.astype(mlp_dt)
        else:
            freqs = jnp.arange(1, num_free + 1, dtype=mlp_dt) / jnp.asarray(
                0.5 * fiber_dim, dtype=mlp_dt
            )
        feature_width = feat_fwd.shape[1]
        fwd_tile = jnp.broadcast_to(
            feat_fwd[:, None, :], (num_edges, num_free, feature_width)
        )
        rev_tile = jnp.broadcast_to(
            feat_rev[:, None, :], (num_edges, num_free, feature_width)
        )
        freq_tile = jnp.broadcast_to(freqs[None, :, None], (num_edges, num_free, 1))
        in_fwd = jnp.concatenate((fwd_tile, freq_tile), axis=-1).reshape(
            (num_edges * num_free, feature_width + 1)
        )
        in_rev = jnp.concatenate((rev_tile, freq_tile), axis=-1).reshape(
            (num_edges * num_free, feature_width + 1)
        )
        half = jnp.asarray(0.5, dtype=mlp_dt)
        fwd = jax.vmap(self.mlp)(in_fwd).reshape((num_edges, num_free))
        rev = jax.vmap(self.mlp)(in_rev).reshape((num_edges, num_free))
        return (half * (fwd - rev)).astype(real_dtype)

    def _resolve_modal_fiber_dim(
        self,
        num_modes: int,
        fiber_dim: int | None,
        context: EdgeTransportContext,
        /,
    ) -> int:
        if fiber_dim is not None:
            resolved = positive_integer(fiber_dim, "fiber_dim")
            if self.source_fiber_dim is not None and resolved != self.source_fiber_dim:
                raise ValueError(
                    f"fiber_dim ({resolved}) does not match self.source_fiber_dim "
                    f"({self.source_fiber_dim})."
                )
        elif self.source_fiber_dim is not None:
            resolved = self.source_fiber_dim
        elif context.fiber_frequencies is not None:
            num_free = context.fiber_frequencies.shape[0]
            if num_modes == num_free + 1:
                resolved = 2 * num_free + 1
            elif num_modes == num_free + 2:
                resolved = 2 * num_free + 2
            else:
                raise ValueError(
                    f"modal_values mode count ({num_modes}) is incompatible with "
                    f"fiber_frequencies length ({num_free})."
                )
        elif num_modes == 1:
            resolved = 1
        else:
            raise ValueError(
                "Explicit fiber_dim is required for modal application when transport "
                "fiber_dim is unset and num_modes > 1."
            )
        expected_modes = resolved // 2 + 1
        if num_modes != expected_modes:
            raise ValueError(
                f"modal_values mode count ({num_modes}) does not match fiber_dim "
                f"({resolved}, expected {expected_modes} rfft modes)."
            )
        return resolved

    def _prepare_modal_inputs(
        self,
        modal_values: ArrayLike,
        context: EdgeTransportContext | None,
        fiber_dim: int | None,
        /,
    ) -> tuple[Array, Array, Array, EdgeTransportContext, int, np.dtype]:
        modal = _as_modal_values(modal_values, expected_edges=None, expected_modes=None)
        feat_fwd, feat_rev, resolved_ctx = self._edge_feature_pairs(
            context, modal.shape[0]
        )
        resolved_fiber = self._resolve_modal_fiber_dim(
            modal.shape[1], fiber_dim, resolved_ctx
        )
        real_dt = _real_dtype_of(
            canonical_dtype(join_precision_dtype(self._mlp_dtype(), modal.dtype))
        )
        return modal, feat_fwd, feat_rev, resolved_ctx, resolved_fiber, real_dt

    def _apply_modal_impl(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None,
        fiber_dim: int | None,
        adjoint: bool,
    ) -> Array:
        match self.head:
            case "delay":
                modal, feat_fwd, feat_rev, _, resolved_fiber, real_dt = (
                    self._prepare_modal_inputs(modal_values, context, fiber_dim)
                )
                lags = self._predict_delay_lags(feat_fwd, feat_rev, real_dt)
                spectrum = _delay_rfft_spectrum(
                    lags, resolved_fiber, self.period, real_dt
                )
                return _apply_modal_spectrum(modal, spectrum, adjoint=adjoint)
            case "circulant":
                modal, feat_fwd, feat_rev, resolved_ctx, resolved_fiber, real_dt = (
                    self._prepare_modal_inputs(modal_values, context, fiber_dim)
                )
                phases = self._predict_circulant_phases(
                    feat_fwd, feat_rev, resolved_fiber, resolved_ctx, real_dt
                )
                spectrum = _circulant_rfft_spectrum(phases, None, resolved_fiber, real_dt)
                return _apply_modal_spectrum(modal, spectrum, adjoint=adjoint)
            case "low_rank_cayley" | "orthogonal":
                raise NotImplementedError(
                    f"ContinuousConnectionTransport with head={self.head!r} does not "
                    "support a modal fast path."
                )
            case _:
                assert_never(self.head)

    def apply_modal(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        return self._apply_modal_impl(
            modal_values, context=context, fiber_dim=fiber_dim, adjoint=False
        )

    def apply_modal_adjoint(
        self,
        modal_values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
        fiber_dim: int | None = None,
    ) -> Array:
        return self._apply_modal_impl(
            modal_values, context=context, fiber_dim=fiber_dim, adjoint=True
        )

    def _apply_impl(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None,
        adjoint: bool,
    ) -> Array:
        vals = _as_edge_fiber_values(
            values,
            expected_edges=None,
            expected_fiber=self.source_fiber_dim,
        )
        num_edges, fiber_dim = vals.shape[0], vals.shape[1]
        feat_fwd, feat_rev, resolved_ctx = self._edge_feature_pairs(context, num_edges)
        mlp_dt = self._mlp_dtype()
        out_dtype = canonical_dtype(join_precision_dtype(mlp_dt, vals.dtype))
        real_dt = _real_dtype_of(out_dtype)

        match self.head:
            case "delay":
                lags = self._predict_delay_lags(feat_fwd, feat_rev, real_dt)
                spectrum = _delay_rfft_spectrum(lags, fiber_dim, self.period, real_dt)
                return _apply_rfft_spectrum(vals, spectrum, fiber_dim, adjoint=adjoint)
            case "circulant":
                phases = self._predict_circulant_phases(
                    feat_fwd, feat_rev, fiber_dim, resolved_ctx, real_dt
                )
                spectrum = _circulant_rfft_spectrum(phases, None, fiber_dim, real_dt)
                return _apply_rfft_spectrum(vals, spectrum, fiber_dim, adjoint=adjoint)
            case "low_rank_cayley":
                if num_edges == 0:
                    return jnp.zeros(vals.shape, dtype=out_dtype)
                half = jnp.asarray(0.5, dtype=mlp_dt)
                fwd = jax.vmap(self.mlp)(feat_fwd).reshape(
                    (num_edges, 2, fiber_dim, self.rank)
                )
                rev = jax.vmap(self.mlp)(feat_rev).reshape(
                    (num_edges, 2, fiber_dim, self.rank)
                )
                # Swapping endpoints (u, v) swaps left and right factors, flipping
                # S = U V^T - V U^T to -S and guaranteeing P(x, x) = I.
                left = (half * (fwd[:, 0] + rev[:, 1])).astype(real_dt)
                right = (half * (fwd[:, 1] + rev[:, 0])).astype(real_dt)
                return _apply_low_rank_cayley(left, right, vals, adjoint=adjoint)
            case "orthogonal":
                if num_edges == 0:
                    return jnp.zeros(vals.shape, dtype=out_dtype)
                if self.transform is None:
                    raise RuntimeError(
                        "ContinuousConnectionTransport(head='orthogonal') is missing "
                        "its OrthogonalTransform."
                    )
                half = jnp.asarray(0.5, dtype=mlp_dt)
                fwd = jax.vmap(self.mlp)(feat_fwd)
                rev = jax.vmap(self.mlp)(feat_rev)
                packed = (half * (fwd - rev)).astype(real_dt)
                matrices = self.transform(packed)
                return _contract_edge_matrices(matrices, vals, adjoint=adjoint)
            case _:
                assert_never(self.head)

    def apply(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        return self._apply_impl(values, context=context, adjoint=False)

    def apply_adjoint(
        self,
        values: ArrayLike,
        /,
        *,
        context: EdgeTransportContext | None = None,
    ) -> Array:
        return self._apply_impl(values, context=context, adjoint=True)


__all__ = [
    "AbstractEdgeTransport",
    "CirculantOrthogonalTransport",
    "ContinuousConnectionHead",
    "ContinuousConnectionTransport",
    "DelayEdgeTransport",
    "DenseOrthogonalTransport",
    "DiagonalEdgeTransport",
    "EdgeTransportContext",
    "EdgeTransportKind",
    "FixedMatrixEdgeTransport",
    "GeneralRestrictionTransport",
    "IdentityEdgeTransport",
    "LowRankCayleyTransport",
    "TransportOrthogonalityEvidence",
    "project_to_circulant_orthogonal",
]

for _artifact_type in (
    EdgeTransportContext,
    TransportOrthogonalityEvidence,
    IdentityEdgeTransport,
    DelayEdgeTransport,
    CirculantOrthogonalTransport,
    DiagonalEdgeTransport,
    LowRankCayleyTransport,
    DenseOrthogonalTransport,
    FixedMatrixEdgeTransport,
    GeneralRestrictionTransport,
    ContinuousConnectionTransport,
):
    register_artifact_value(
        f"phydrax.graph.transport:{_artifact_type.__name__}",
        _artifact_type,
    )

del _artifact_type
