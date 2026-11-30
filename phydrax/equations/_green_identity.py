#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact Green and Lagrange boundary identities for linear PDEs and conservative fluxes."""

from __future__ import annotations

import abc
import math
from collections.abc import Callable, Mapping, Sequence
from numbers import Complex, Real
from typing import assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.experimental.jet import jet
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    optional_identifier,
    positive_integer,
    real_number_array,
    unique_identifiers,
)
from ..linalg import DensePropertyVerificationPolicy, verify_dense_properties
from ..typing import Bool, checked, ConvertibleToArray, Dim, Float64, parse, Scalar, Size


type BoundaryTraceKind = Literal[
    "dirichlet",
    "neumann",
    "robin",
    "conormal",
    "laplacian",
    "normal_laplacian",
    "derivative",
]


class _SpatialDim(Dim, minimum=1):
    """Spatial dimension of a Green identity."""


def _default_trace_order(kind: BoundaryTraceKind, /) -> int:
    match kind:
        case "dirichlet" | "derivative":
            return 0
        case "neumann" | "robin" | "conormal":
            return 1
        case "laplacian":
            return 2
        case "normal_laplacian":
            return 3
        case _:
            assert_never(kind)


def _default_trace_label(kind: BoundaryTraceKind, order: int, /) -> str:
    match kind:
        case "dirichlet":
            return "u"
        case "neumann":
            return "dn_u"
        case "robin":
            return "robin_u"
        case "conormal":
            return "conormal_u"
        case "laplacian":
            return "lap_u"
        case "normal_laplacian":
            return "dn_lap_u"
        case "derivative":
            return f"d{order}_u"
        case _:
            assert_never(kind)


def _normalize_shift(value: float | complex, name: str, /) -> float | complex:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real or complex scalar.")
    if isinstance(value, Real):
        real_val = float(value)
        if not math.isfinite(real_val):
            raise ValueError(f"{name} must be finite.")
        return real_val
    if isinstance(value, Complex):
        real_val = float(value.real)
        imag_val = float(value.imag)
        if not (math.isfinite(real_val) and math.isfinite(imag_val)):
            raise ValueError(f"{name} must be finite.")
        return real_val if imag_val == 0.0 else complex(real_val, imag_val)
    raise TypeError(f"{name} must be a finite real or complex scalar.")


def _shift_fingerprint(shift: float | complex, /) -> dict[str, float]:
    if isinstance(shift, complex):
        return {"real": float(shift.real), "imag": float(shift.imag)}
    return {"real": float(shift), "imag": 0.0}


def _promote_pair(left: Array, right: Array, /) -> tuple[Array, Array]:
    dtype = jnp.result_type(left.dtype, right.dtype)
    left_out = left if left.dtype == dtype else left.astype(dtype)
    right_out = right if right.dtype == dtype else right.astype(dtype)
    return left_out, right_out


def _scale_by_scalar(array: Array, scalar: float | complex, /) -> Array:
    if isinstance(scalar, complex):
        target_dtype = jnp.result_type(array.dtype, jnp.complex128)
    else:
        target_dtype = jnp.result_type(array.dtype, jnp.float64)
    cast_array = array if array.dtype == target_dtype else array.astype(target_dtype)
    return cast_array * jnp.asarray(scalar, dtype=target_dtype)


def _validate_coords(coords: ArrayLike, spatial_dim: int, name: str, /) -> Array:
    arr = jnp.asarray(coords, dtype=jnp.float64)
    if arr.ndim < 1 or arr.shape[-1] != spatial_dim:
        raise ValueError(
            f"{name} must have trailing spatial dimension {spatial_dim}; got shape {arr.shape}."
        )
    return arr


def _validate_normals(
    normals: ArrayLike,
    coords_batch_shape: tuple[int, ...],
    spatial_dim: int,
    /,
) -> Array:
    arr = jnp.asarray(normals, dtype=jnp.float64)
    if arr.ndim < 1 or arr.shape[-1] != spatial_dim:
        raise ValueError(
            f"normals must have trailing spatial dimension {spatial_dim}; got shape {arr.shape}."
        )
    if arr.shape[:-1] != coords_batch_shape:
        raise ValueError(
            f"normals batch shape {arr.shape[:-1]} does not match coords batch shape "
            f"{coords_batch_shape}."
        )
    return arr


def _require_trace(
    traces: Mapping[str, Array],
    label: str,
    owner: str,
    /,
) -> Array:
    if label not in traces:
        raise KeyError(f"Missing required trace {label!r} for {owner}.")
    return jnp.asarray(traces[label])


def _normalize_trace_batch(
    trace: Array,
    batch_shape: tuple[int, ...],
    label: str,
    /,
) -> Array:
    batch_ndim = len(batch_shape)
    if trace.shape[:batch_ndim] != batch_shape:
        raise ValueError(
            f"Trace {label!r} leading shape {trace.shape[:batch_ndim]} does not match "
            f"expected batch shape {batch_shape}."
        )
    if trace.ndim == batch_ndim:
        return trace[..., None]
    if trace.ndim == batch_ndim + 1:
        return trace
    raise ValueError(
        f"Scalar trace {label!r} must have shape {batch_shape} or "
        f"{batch_shape + ('num_tests',)}; got {trace.shape}."
    )


def _parse_derivative_order(label: str, /) -> int | None:
    if label.startswith("d") and label.endswith("_u") and len(label) > 3:
        middle = label[1:-2]
        if middle.isdigit():
            return int(middle)
    return None


def _eval_batched_point_fn(
    point_fn: Callable[[Array], Array],
    coords: Array,
    /,
) -> Array:
    batch_shape = coords.shape[:-1]
    spatial_dim = coords.shape[-1]
    if not batch_shape:
        return point_fn(coords)
    flat = coords.reshape((-1, spatial_dim))
    values = jax.vmap(point_fn)(flat)
    return values.reshape(batch_shape + values.shape[1:])


def _eval_batched_pair_fn(
    pair_fn: Callable[[Array, Array], Array],
    coords: Array,
    normals: Array,
    /,
) -> Array:
    batch_shape = coords.shape[:-1]
    spatial_dim = coords.shape[-1]
    if not batch_shape:
        return pair_fn(coords, normals)
    flat_coords = coords.reshape((-1, spatial_dim))
    flat_normals = normals.reshape((-1, spatial_dim))
    values = jax.vmap(pair_fn)(flat_coords, flat_normals)
    return values.reshape(batch_shape + values.shape[1:])


def _nth_1d_derivative_fn(
    fn: Callable[[Array], Array],
    order: int,
    /,
) -> Callable[[Array], Array]:
    current = fn
    for _ in range(order):
        prev = current

        def _deriv(x: Array, _prev: Callable[[Array], Array] = prev) -> Array:
            return jax.jvp(_prev, (x,), (jnp.ones((1,), dtype=x.dtype),))[1]

        current = _deriv
    return current


def _directional_second_deriv(
    fn: Callable[[Array], Array],
    x: Array,
    direction: Array,
    /,
) -> Array:
    def _first(z: Array) -> Array:
        return jax.jvp(fn, (z,), (direction,))[1]

    return jax.jvp(_first, (x,), (direction,))[1]


def _laplacian_at_point(fn: Callable[[Array], Array], x: Array, /) -> Array:
    dim = x.shape[0]
    one = jnp.asarray(1.0, dtype=x.dtype)
    total: Array | None = None
    for axis in range(dim):
        basis = jnp.zeros((dim,), dtype=x.dtype).at[axis].set(one)
        d2 = _directional_second_deriv(fn, x, basis)
        total = d2 if total is None else total + d2
    if total is None:
        raise RuntimeError("Laplacian requires spatial_dim >= 1.")
    return total


def _extract_grad_trace(fn: Callable[[Array], Array], coords: Array, /) -> Array:
    def _grad_pt(x: Array) -> Array:
        return jnp.moveaxis(jax.jacfwd(fn)(x), -1, 0)

    return _eval_batched_point_fn(_grad_pt, coords)


def _extract_dn_trace(
    fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    /,
) -> Array:
    def _dn_pt(x: Array, n: Array) -> Array:
        return jax.jvp(fn, (x,), (n.astype(x.dtype),))[1]

    return _eval_batched_pair_fn(_dn_pt, coords, normals)


def _extract_conormal_trace(
    fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    diffusion: Array | None,
    /,
) -> Array:
    if diffusion is None:
        raise ValueError("conormal_u trace requires a diffusion tensor.")

    def _conormal_pt(x: Array, n: Array) -> Array:
        conormal = ein.contract("ij,j->i", diffusion.astype(x.dtype), n.astype(x.dtype))
        return jax.jvp(fn, (x,), (conormal,))[1]

    return _eval_batched_pair_fn(_conormal_pt, coords, normals)


def _extract_dn_lap_trace(
    fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    /,
) -> Array:
    def _lap_fn(x: Array) -> Array:
        return _laplacian_at_point(fn, x)

    def _dn_lap_pt(x: Array, n: Array) -> Array:
        return jax.jvp(_lap_fn, (x,), (n.astype(x.dtype),))[1]

    return _eval_batched_pair_fn(_dn_lap_pt, coords, normals)


def _extract_ad_trace_for_label(
    fn: Callable[[Array], Array],
    coords: Array,
    normals: Array,
    label: str,
    *,
    diffusion: Array | None = None,
) -> Array:
    match label:
        case "u":
            return _eval_batched_point_fn(fn, coords)
        case "grad_u":
            return _extract_grad_trace(fn, coords)
        case "dn_u":
            return _extract_dn_trace(fn, coords, normals)
        case "conormal_u":
            return _extract_conormal_trace(fn, coords, normals, diffusion)
        case "lap_u":
            return _eval_batched_point_fn(lambda x: _laplacian_at_point(fn, x), coords)
        case "dn_lap_u":
            return _extract_dn_lap_trace(fn, coords, normals)
        case _:
            deriv_order = _parse_derivative_order(label)
            if deriv_order is not None:
                if coords.shape[-1] != 1:
                    raise ValueError(
                        f"1D derivative trace {label!r} requires spatial_dim == 1; "
                        f"got {coords.shape[-1]}."
                    )
                return _eval_batched_point_fn(
                    _nth_1d_derivative_fn(fn, deriv_order), coords
                )
            raise ValueError(f"Unsupported boundary trace label {label!r}.")


def _normalize_trace_components(
    components: Sequence[TraceComponent],
    patch: str,
    role: str,
    /,
) -> tuple[TraceComponent, ...]:
    if isinstance(components, (str, bytes)):
        raise TypeError(f"{role}[{patch!r}] must be a sequence of TraceComponent values.")
    result: list[TraceComponent] = []
    seen_labels: set[str] = set()
    for component in components:
        if not isinstance(component, TraceComponent):
            raise TypeError(
                f"{role}[{patch!r}] entries must be TraceComponent instances; "
                f"got {type(component).__name__}."
            )
        if component.label in seen_labels:
            raise ValueError(
                f"Duplicate trace label {component.label!r} in {role}[{patch!r}]."
            )
        seen_labels.add(component.label)
        result.append(component)
    return tuple(result)


@final
class TraceComponent(StrictModule, NonTrainableState):
    """Canonical description of one boundary trace component in a Green identity."""

    kind: BoundaryTraceKind = eqx.field(static=True)
    order: int = eqx.field(static=True)
    label: str = eqx.field(static=True)
    component_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: BoundaryTraceKind,
        order: int | None = None,
        label: str | None = None,
    ) -> None:
        kind_ = parse(kind, BoundaryTraceKind, "kind")
        order_ = (
            _default_trace_order(kind_)
            if order is None
            else nonnegative_integer(order, "order")
        )
        label_ = (
            _default_trace_label(kind_, order_)
            if label is None
            else canonical_identifier(label, "label")
        )
        self.kind = kind_
        self.order = order_
        self.label = label_
        self.component_id = canonical_fingerprint(
            {
                "kind": "boundary-trace-component",
                "trace_kind": kind_,
                "order": order_,
                "label": label_,
            }
        )


def _resolve_patch_order(
    all_keys: set[str],
    patch_order: Sequence[str] | None,
    /,
) -> tuple[str, ...]:
    for key in all_keys:
        canonical_identifier(key, "patch")
    if patch_order is None:
        if not all_keys:
            raise ValueError("BoundaryPartition requires at least one patch.")
        return tuple(sorted(all_keys))
    order_ = unique_identifiers(patch_order, "patch_order")
    unknown_patches = sorted(all_keys - set(order_))
    if unknown_patches:
        raise ValueError(
            f"BoundaryPartition received patches absent from patch_order: "
            f"{unknown_patches}."
        )
    return order_


def _normalize_patch_roles(
    patch: str,
    prescribed_map: Mapping[str, Sequence[TraceComponent]],
    encoded_map: Mapping[str, Sequence[TraceComponent]],
    auxiliary_map: Mapping[str, Sequence[TraceComponent]],
    /,
) -> tuple[
    tuple[TraceComponent, ...],
    tuple[TraceComponent, ...],
    tuple[TraceComponent, ...],
]:
    p_traces = _normalize_trace_components(
        prescribed_map.get(patch, ()), patch, "prescribed"
    )
    e_traces = _normalize_trace_components(
        encoded_map.get(patch, ()), patch, "unknown_encoded"
    )
    a_traces = _normalize_trace_components(
        auxiliary_map.get(patch, ()), patch, "unknown_auxiliary"
    )
    p_labels = {c.label for c in p_traces}
    e_labels = {c.label for c in e_traces}
    a_labels = {c.label for c in a_traces}
    overlap = (p_labels & e_labels) | (p_labels & a_labels) | (e_labels & a_labels)
    if overlap:
        raise ValueError(
            f"BoundaryPartition patch {patch!r} has overlapping trace labels: "
            f"{sorted(overlap)}."
        )
    return p_traces, e_traces, a_traces


@final
class BoundaryPartition(StrictModule, NonTrainableState):
    """Partition of boundary trace components across patches into prescribed and unknowns."""

    prescribed: frozendict[str, tuple[TraceComponent, ...]] = eqx.field(static=True)
    unknown_encoded: frozendict[str, tuple[TraceComponent, ...]] = eqx.field(static=True)
    unknown_auxiliary: frozendict[str, tuple[TraceComponent, ...]] = eqx.field(
        static=True
    )
    patch_order: tuple[str, ...] = eqx.field(static=True)
    partition_id: str = eqx.field(static=True)

    def __init__(
        self,
        prescribed: Mapping[str, Sequence[TraceComponent]],
        unknown_encoded: Mapping[str, Sequence[TraceComponent]] | None = None,
        unknown_auxiliary: Mapping[str, Sequence[TraceComponent]] | None = None,
        *,
        patch_order: Sequence[str] | None = None,
    ) -> None:
        encoded_map = {} if unknown_encoded is None else dict(unknown_encoded)
        auxiliary_map = {} if unknown_auxiliary is None else dict(unknown_auxiliary)
        prescribed_map = dict(prescribed)

        all_keys: set[str] = set(prescribed_map) | set(encoded_map) | set(auxiliary_map)
        order_ = _resolve_patch_order(all_keys, patch_order)

        norm_prescribed: dict[str, tuple[TraceComponent, ...]] = {}
        norm_encoded: dict[str, tuple[TraceComponent, ...]] = {}
        norm_auxiliary: dict[str, tuple[TraceComponent, ...]] = {}
        for patch in order_:
            p_traces, e_traces, a_traces = _normalize_patch_roles(
                patch, prescribed_map, encoded_map, auxiliary_map
            )
            norm_prescribed[patch] = p_traces
            norm_encoded[patch] = e_traces
            norm_auxiliary[patch] = a_traces

        self.prescribed = frozendict(norm_prescribed)
        self.unknown_encoded = frozendict(norm_encoded)
        self.unknown_auxiliary = frozendict(norm_auxiliary)
        self.patch_order = order_
        self.partition_id = canonical_fingerprint(
            {
                "kind": "boundary-trace-partition",
                "patch_order": list(order_),
                "patches": [
                    {
                        "patch": patch,
                        "prescribed": [c.component_id for c in norm_prescribed[patch]],
                        "unknown_encoded": [c.component_id for c in norm_encoded[patch]],
                        "unknown_auxiliary": [
                            c.component_id for c in norm_auxiliary[patch]
                        ],
                    }
                    for patch in order_
                ],
            }
        )

    @checked
    def validate_against_identity(self, identity: AbstractGreenIdentity, /) -> None:
        """Verify that every patch covers all Cauchy traces required by ``identity``."""
        required_labels = frozenset(c.label for c in identity.cauchy_traces)
        for patch in self.patch_order:
            covered = frozenset(
                c.label
                for c in (
                    self.prescribed[patch]
                    + self.unknown_encoded[patch]
                    + self.unknown_auxiliary[patch]
                )
            )
            missing = sorted(required_labels - covered)
            if missing:
                raise ValueError(
                    f"BoundaryPartition patch {patch!r} is missing required Cauchy "
                    f"trace labels for {type(identity).__name__}: {missing}."
                )


@final
class NonlinearFluxIBP(StrictModule, NonTrainableState):
    """Boundary and volume integrands produced by conservative flux integration by parts.

    Satisfies ``int_Omega phi div F(u) dx = int_{dOmega} boundary_integrand ds
    + int_Omega volume_integrand dx``.
    """

    boundary_integrand: Array
    volume_integrand: Array

    def __init__(
        self,
        *,
        boundary_integrand: ArrayLike,
        volume_integrand: ArrayLike,
    ) -> None:
        self.boundary_integrand = jnp.asarray(boundary_integrand)
        self.volume_integrand = jnp.asarray(volume_integrand)


class AbstractGreenIdentity(StrictModule, NonTrainableState):
    """Abstract exact Green or Lagrange identity for a linear differential operator.

    Encodes the exact bilinear integration-by-parts identity
    ``int_Omega (phi L u - u L* phi) dx = int_{dOmega} J[u, phi] . n ds``
    where ``J[u, phi] . n = sum_c concomitant_weights[c] * u_traces[c]``.
    """

    __strict_abstract__ = True

    identity_id: eqx.AbstractVar[str]
    spatial_dim: eqx.AbstractVar[int]
    order: eqx.AbstractVar[int]
    cauchy_traces: eqx.AbstractVar[tuple[TraceComponent, ...]]
    required_test_traces: eqx.AbstractVar[tuple[str, ...]]

    @abc.abstractmethod
    def concomitant_weights(
        self,
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> frozendict[str, Array]:
        """Return boundary weights multiplying each Cauchy trace of ``u``."""
        raise NotImplementedError

    def boundary_bilinear(
        self,
        u_traces: Mapping[str, Array],
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> Array:
        """Evaluate the outward boundary concomitant ``J[u, phi] . n``."""
        weights = self.concomitant_weights(phi_traces, normals, coords)
        total: Array | None = None
        for component in self.cauchy_traces:
            label = component.label
            u_val = _require_trace(u_traces, label, type(self).__name__)
            weight = weights[label]
            if u_val.ndim == weight.ndim - 1:
                u_val = u_val[..., None]
            elif u_val.ndim != weight.ndim:
                raise ValueError(
                    f"u trace {label!r} shape {u_val.shape} is incompatible with "
                    f"concomitant weight shape {weight.shape}."
                )
            u_val, weight = _promote_pair(u_val, weight)
            term = weight * u_val
            total = term if total is None else total + term
        if total is None:
            raise RuntimeError("Green identity declared no Cauchy traces.")
        return total

    @abc.abstractmethod
    def apply_linear_operator(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        """Evaluate ``L u`` at ``coords`` via exact JAX automatic differentiation."""
        raise NotImplementedError

    @abc.abstractmethod
    def apply_adjoint_operator(
        self,
        phi_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        """Evaluate ``L* phi`` at ``coords`` via exact JAX automatic differentiation."""
        raise NotImplementedError

    @property
    def is_spacetime(self) -> bool:
        """Whether this Green identity operates on space-time coordinates ``(x, t)``."""
        return False

    @property
    def has_conservative_flux(self) -> bool:
        """Whether this Green identity attaches a conservative nonlinear flux term."""
        return False

    def nonlinear_flux_ibp(
        self,
        *,
        u_boundary: Array,
        phi_boundary: Array,
        boundary_normals: Array,
        u_volume: Array,
        phi_grad_volume: Array,
    ) -> NonlinearFluxIBP | None:
        """Optional integration-by-parts hook for conservative nonlinear fluxes."""
        del u_boundary, phi_boundary, boundary_normals, u_volume, phi_grad_volume
        return None

    def apply_conservative_flux_divergence(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array | None:
        """Optional strong-form evaluation of the conservative nonlinear flux divergence."""
        del u_fn, coords
        return None

    @checked
    def extract_cauchy_traces(
        self,
        fn: Callable[[Array], Array],
        coords: ArrayLike,
        normals: ArrayLike,
        /,
    ) -> frozendict[str, Array]:
        """Extract exact Cauchy traces of ``fn`` on boundary ``coords`` via JAX AD."""
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        normals_arr = _validate_normals(normals, coords_arr.shape[:-1], self.spatial_dim)
        return frozendict(
            {
                component.label: _extract_ad_trace_for_label(
                    fn, coords_arr, normals_arr, component.label
                )
                for component in self.cauchy_traces
            }
        )

    @checked
    def extract_test_traces(
        self,
        fn: Callable[[Array], Array],
        coords: ArrayLike,
        normals: ArrayLike,
        /,
    ) -> frozendict[str, Array]:
        """Extract exact required test traces of ``fn`` on boundary ``coords`` via JAX AD."""
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        normals_arr = _validate_normals(normals, coords_arr.shape[:-1], self.spatial_dim)
        return frozendict(
            {
                label: _extract_ad_trace_for_label(fn, coords_arr, normals_arr, label)
                for label in self.required_test_traces
            }
        )


@final
class EllipticGreenIdentity(AbstractGreenIdentity):
    """Exact Green identity for ``L u = -div(A grad u) + sigma u`` in ``d >= 1``.

    Supports isotropic diffusion (``diffusion=None``, ``A = I``) and constant
    symmetric positive-definite diffusion tensors ``A`` with real or complex
    scalar shift ``sigma``.
    """

    __strict_contract__ = True

    spatial_dim: Size[_SpatialDim] = eqx.field(static=True)
    order: int = eqx.field(static=True)
    diffusion: Float64[_SpatialDim, _SpatialDim] | None
    shift: float | complex = eqx.field(static=True)
    cauchy_traces: tuple[TraceComponent, ...] = eqx.field(static=True)
    required_test_traces: tuple[str, ...] = eqx.field(static=True)
    identity_id: str = eqx.field(static=True)

    def __init__(
        self,
        spatial_dim: int,
        *,
        diffusion: ConvertibleToArray | None = None,
        shift: float | complex = 0.0,
    ) -> None:
        dim = positive_integer(spatial_dim, "spatial_dim")
        shift_ = _normalize_shift(shift, "shift")

        if diffusion is None:
            diffusion_arr: Array | None = None
            cauchy = (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("neumann", 1, "dn_u"),
            )
            test_traces = ("u", "dn_u")
            diffusion_fp: str | None = None
        else:
            host = real_number_array(diffusion, "diffusion")
            if host.shape != (dim, dim):
                raise ValueError(
                    f"diffusion must have shape ({dim}, {dim}); got {host.shape}."
                )
            if not np.all(np.isfinite(host)):
                raise ValueError("diffusion must be finite.")
            evidence = verify_dense_properties(
                jnp.asarray(host, dtype=jnp.float64),
                policy=DensePropertyVerificationPolicy(
                    require_hermitian=True,
                    require_positive_definite=True,
                ),
            )
            if not bool(np.asarray(evidence.successful)):
                raise ValueError(
                    "EllipticGreenIdentity diffusion tensor must be symmetric positive definite."
                )
            diffusion_arr = evidence.matrix.astype(jnp.float64)
            cauchy = (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("conormal", 1, "conormal_u"),
            )
            test_traces = ("u", "grad_u")
            diffusion_fp = array_tree_fingerprint(diffusion_arr)

        self.spatial_dim = dim
        self.order = 2
        self.diffusion = diffusion_arr
        self.shift = shift_
        self.cauchy_traces = cauchy
        self.required_test_traces = test_traces
        self.identity_id = canonical_fingerprint(
            {
                "kind": "elliptic-green-identity",
                "spatial_dim": dim,
                "diffusion": diffusion_fp,
                "shift": _shift_fingerprint(shift_),
            }
        )

    def concomitant_weights(
        self,
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> frozendict[str, Array]:
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        batch_shape = coords_arr.shape[:-1]
        normals_arr = _validate_normals(normals, batch_shape, self.spatial_dim)
        phi_u = _normalize_trace_batch(
            _require_trace(phi_traces, "u", "EllipticGreenIdentity"),
            batch_shape,
            "u",
        )
        if self.diffusion is None:
            phi_dn = _normalize_trace_batch(
                _require_trace(phi_traces, "dn_u", "EllipticGreenIdentity"),
                batch_shape,
                "dn_u",
            )
            phi_u, phi_dn = _promote_pair(phi_u, phi_dn)
            return frozendict({"u": phi_dn, "dn_u": -phi_u})

        if "conormal_u" in phi_traces:
            phi_conormal = _normalize_trace_batch(
                jnp.asarray(phi_traces["conormal_u"]),
                batch_shape,
                "conormal_u",
            )
        else:
            grad_phi = _require_trace(phi_traces, "grad_u", "EllipticGreenIdentity")
            batch_ndim = len(batch_shape)
            if grad_phi.shape[:batch_ndim] != batch_shape:
                raise ValueError(
                    f"grad_u leading shape {grad_phi.shape[:batch_ndim]} does not "
                    f"match batch shape {batch_shape}."
                )
            if grad_phi.ndim == batch_ndim + 1:
                grad_phi = grad_phi[..., None]
            if (
                grad_phi.ndim != batch_ndim + 2
                or grad_phi.shape[batch_ndim] != self.spatial_dim
            ):
                raise ValueError(
                    f"grad_u must have shape {batch_shape + (self.spatial_dim, 'num_tests')}; "
                    f"got {grad_phi.shape}."
                )
            dtype = jnp.result_type(
                grad_phi.dtype, self.diffusion.dtype, normals_arr.dtype
            )
            grad_cast = grad_phi.astype(dtype)
            a_cast = self.diffusion.astype(dtype)
            n_cast = normals_arr.astype(dtype)
            phi_conormal = ein.contract("...i,ij,...jm->...m", n_cast, a_cast, grad_cast)

        phi_u, phi_conormal = _promote_pair(phi_u, phi_conormal)
        return frozendict({"u": phi_conormal, "conormal_u": -phi_u})

    def _apply_self_adjoint_operator(
        self,
        fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        diffusion = self.diffusion
        shift = self.shift

        def _point_op(x: Array) -> Array:
            if diffusion is None:
                diff_term = -_laplacian_at_point(fn, x)
            else:
                hess = jax.jacfwd(jax.jacfwd(fn))(x)
                a_cast = diffusion.astype(hess.dtype)
                diff_term = -ein.contract("ij,...ij->...", a_cast, hess)
            if shift == 0.0:
                return diff_term
            val = fn(x)
            shifted = _scale_by_scalar(val, shift)
            diff_term, shifted = _promote_pair(diff_term, shifted)
            return diff_term + shifted

        return _eval_batched_point_fn(_point_op, coords_arr)

    @checked
    def apply_linear_operator(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self._apply_self_adjoint_operator(u_fn, coords)

    @checked
    def apply_adjoint_operator(
        self,
        phi_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self._apply_self_adjoint_operator(phi_fn, coords)

    @checked
    def extract_cauchy_traces(
        self,
        fn: Callable[[Array], Array],
        coords: ArrayLike,
        normals: ArrayLike,
        /,
    ) -> frozendict[str, Array]:
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        normals_arr = _validate_normals(normals, coords_arr.shape[:-1], self.spatial_dim)
        return frozendict(
            {
                component.label: _extract_ad_trace_for_label(
                    fn,
                    coords_arr,
                    normals_arr,
                    component.label,
                    diffusion=self.diffusion,
                )
                for component in self.cauchy_traces
            }
        )


@final
class BiharmonicGreenIdentity(AbstractGreenIdentity):
    """Exact Green identity for the biharmonic operator ``L u = Delta^2 u + sigma u``."""

    spatial_dim: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    shift: float | complex = eqx.field(static=True)
    cauchy_traces: tuple[TraceComponent, ...] = eqx.field(static=True)
    required_test_traces: tuple[str, ...] = eqx.field(static=True)
    identity_id: str = eqx.field(static=True)

    def __init__(
        self,
        spatial_dim: int,
        /,
        *,
        shift: float | complex = 0.0,
    ) -> None:
        dim = positive_integer(spatial_dim, "spatial_dim")
        if dim < 2:
            raise ValueError("BiharmonicGreenIdentity requires spatial_dim >= 2.")
        shift_ = _normalize_shift(shift, "shift")
        cauchy = (
            TraceComponent("dirichlet", 0, "u"),
            TraceComponent("neumann", 1, "dn_u"),
            TraceComponent("laplacian", 2, "lap_u"),
            TraceComponent("normal_laplacian", 3, "dn_lap_u"),
        )
        self.spatial_dim = dim
        self.order = 4
        self.shift = shift_
        self.cauchy_traces = cauchy
        self.required_test_traces = ("u", "dn_u", "lap_u", "dn_lap_u")
        self.identity_id = canonical_fingerprint(
            {
                "kind": "biharmonic-green-identity",
                "spatial_dim": dim,
                "shift": _shift_fingerprint(shift_),
            }
        )

    def concomitant_weights(
        self,
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> frozendict[str, Array]:
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        batch_shape = coords_arr.shape[:-1]
        _validate_normals(normals, batch_shape, self.spatial_dim)
        phi_u = _normalize_trace_batch(
            _require_trace(phi_traces, "u", "BiharmonicGreenIdentity"),
            batch_shape,
            "u",
        )
        phi_dn = _normalize_trace_batch(
            _require_trace(phi_traces, "dn_u", "BiharmonicGreenIdentity"),
            batch_shape,
            "dn_u",
        )
        phi_lap = _normalize_trace_batch(
            _require_trace(phi_traces, "lap_u", "BiharmonicGreenIdentity"),
            batch_shape,
            "lap_u",
        )
        phi_dn_lap = _normalize_trace_batch(
            _require_trace(phi_traces, "dn_lap_u", "BiharmonicGreenIdentity"),
            batch_shape,
            "dn_lap_u",
        )
        dtype = jnp.result_type(
            phi_u.dtype, phi_dn.dtype, phi_lap.dtype, phi_dn_lap.dtype
        )
        return frozendict(
            {
                "u": -phi_dn_lap.astype(dtype),
                "dn_u": phi_lap.astype(dtype),
                "lap_u": -phi_dn.astype(dtype),
                "dn_lap_u": phi_u.astype(dtype),
            }
        )

    def _apply_biharmonic(
        self,
        fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        coords_arr = _validate_coords(coords, self.spatial_dim, "coords")
        shift = self.shift

        def _lap_fn(x: Array) -> Array:
            return _laplacian_at_point(fn, x)

        def _point_op(x: Array) -> Array:
            bilap = _laplacian_at_point(_lap_fn, x)
            if shift == 0.0:
                return bilap
            shifted = _scale_by_scalar(fn(x), shift)
            bilap, shifted = _promote_pair(bilap, shifted)
            return bilap + shifted

        return _eval_batched_point_fn(_point_op, coords_arr)

    @checked
    def apply_linear_operator(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self._apply_biharmonic(u_fn, coords)

    @checked
    def apply_adjoint_operator(
        self,
        phi_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self._apply_biharmonic(phi_fn, coords)


def _jet_terms_real_1d(
    fn: Callable[[Array], Array],
    x: Array,
    e0: Array,
    order: int,
    /,
) -> tuple[Array, tuple[Array, ...]]:
    zeros = jnp.zeros_like(x)
    series_in = (tuple([e0] + [zeros] * (order - 1)),)
    primal_out, series_out = jet(fn, (x,), series_in)
    return primal_out, tuple(series_out)


def _jet_terms_1d(
    fn: Callable[[Array], Array],
    x: Array,
    e0: Array,
    order: int,
    /,
) -> tuple[Array, tuple[Array, ...]]:
    out_struct = jax.eval_shape(fn, x)
    if jnp.issubdtype(out_struct.dtype, jnp.complexfloating):
        r0, rs = _jet_terms_real_1d(lambda z: jnp.real(fn(z)), x, e0, order)
        i0, is_ = _jet_terms_real_1d(lambda z: jnp.imag(fn(z)), x, e0, order)
        return r0 + 1j * i0, tuple(r + 1j * i for r, i in zip(rs, is_, strict=True))
    return _jet_terms_real_1d(fn, x, e0, order)


@final
class OrderR1DGreenIdentity(AbstractGreenIdentity):
    """Exact Lagrange identity for 1D ``L u = sum_{j=0}^r c_j d_x^j u + sigma u``.

    Optionally attaches a conservative nonlinear flux ``F(u)`` contributing
    ``+d_x F(u)`` with exact integration by parts
    ``int phi d_x F(u) dx = [phi F(u) n]_{dOmega} - int (d_x phi) F(u) dx``.
    """

    spatial_dim: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    coefficients: tuple[float, ...] = eqx.field(static=True)
    shift: float | complex = eqx.field(static=True)
    conservative_flux: Callable[[Array], Array] | None
    cauchy_traces: tuple[TraceComponent, ...] = eqx.field(static=True)
    required_test_traces: tuple[str, ...] = eqx.field(static=True)
    identity_id: str = eqx.field(static=True)

    def __init__(
        self,
        coefficients: Sequence[float],
        /,
        *,
        shift: float | complex = 0.0,
        conservative_flux: Callable[[Array], Array] | None = None,
        flux_id: str | None = None,
    ) -> None:
        if isinstance(coefficients, (str, bytes)):
            raise TypeError("coefficients must be a sequence of finite real numbers.")
        coeffs = tuple(
            finite_real_scalar(value, "coefficients") for value in coefficients
        )
        if len(coeffs) < 2:
            raise ValueError(
                "OrderR1DGreenIdentity requires at least two coefficients (order r >= 1)."
            )
        if coeffs[-1] == 0.0:
            raise ValueError(
                "OrderR1DGreenIdentity leading coefficient c_r must be nonzero."
            )
        shift_ = _normalize_shift(shift, "shift")
        if conservative_flux is not None and not callable(conservative_flux):
            raise TypeError("conservative_flux must be callable or None.")
        flux_tag = optional_identifier(flux_id, "flux_id")
        if conservative_flux is None and flux_tag is not None:
            raise ValueError("flux_id cannot be supplied when conservative_flux is None.")
        if conservative_flux is not None and flux_tag is None:
            raise ValueError("flux_id is required when conservative_flux is provided.")

        order_ = len(coeffs) - 1
        cauchy = (TraceComponent("dirichlet", 0, "u"),) + tuple(
            TraceComponent("derivative", m, f"d{m}_u") for m in range(1, order_)
        )
        test_labels = tuple(component.label for component in cauchy)

        self.spatial_dim = 1
        self.order = order_
        self.coefficients = coeffs
        self.shift = shift_
        self.conservative_flux = conservative_flux
        self.cauchy_traces = cauchy
        self.required_test_traces = test_labels
        self.identity_id = canonical_fingerprint(
            {
                "kind": "order-r-1d-green-identity",
                "coefficients": list(coeffs),
                "shift": _shift_fingerprint(shift_),
                "has_conservative_flux": conservative_flux is not None,
                "flux_id": flux_tag,
            }
        )

    @property
    def has_conservative_flux(self) -> bool:
        return self.conservative_flux is not None

    def concomitant_weights(
        self,
        phi_traces: Mapping[str, Array],
        normals: Array,
        coords: Array,
        /,
    ) -> frozendict[str, Array]:
        coords_arr = _validate_coords(coords, 1, "coords")
        batch_shape = coords_arr.shape[:-1]
        normals_arr = _validate_normals(normals, batch_shape, 1)

        phi_derivs: list[Array] = []
        for label in self.required_test_traces:
            arr = _normalize_trace_batch(
                _require_trace(phi_traces, label, "OrderR1DGreenIdentity"),
                batch_shape,
                label,
            )
            phi_derivs.append(arr)

        common_dtype = jnp.result_type(
            *(arr.dtype for arr in phi_derivs), normals_arr.dtype
        )
        phi_cast = [arr.astype(common_dtype) for arr in phi_derivs]
        normal_scalar = normals_arr[..., 0:1].astype(common_dtype)

        weights: dict[str, Array] = {}
        r = self.order
        for m, component in enumerate(self.cauchy_traces):
            accum = jnp.zeros_like(phi_cast[0])
            for s in range(r - m):
                coeff = self.coefficients[m + 1 + s]
                if coeff == 0.0:
                    continue
                signed = (-1.0) ** s * coeff
                accum = accum + jnp.asarray(signed, dtype=common_dtype) * phi_cast[s]
            weights[component.label] = normal_scalar * accum
        return frozendict(weights)

    def _apply_1d_operator(
        self,
        fn: Callable[[Array], Array],
        coords: Array,
        *,
        adjoint: bool,
    ) -> Array:
        coords_arr = _validate_coords(coords, 1, "coords")
        coeffs = self.coefficients
        order = self.order
        shift = self.shift

        def _point_op(x: Array) -> Array:
            e0 = jnp.ones((1,), dtype=x.dtype)
            y0, derivs = _jet_terms_1d(fn, x, e0, order)
            all_vals = (y0, *derivs)
            total: Array | None = None
            for j, coeff in enumerate(coeffs):
                if coeff == 0.0:
                    continue
                signed = ((-1.0) ** j) * coeff if adjoint else coeff
                val = all_vals[j]
                term = jnp.asarray(signed, dtype=val.dtype) * val
                total = term if total is None else total + term
            if total is None:
                raise RuntimeError("OrderR1DGreenIdentity has no operator terms.")
            if shift == 0.0:
                return total
            shifted = _scale_by_scalar(y0, shift)
            total, shifted = _promote_pair(total, shifted)
            return total + shifted

        return _eval_batched_point_fn(_point_op, coords_arr)

    @checked
    def apply_linear_operator(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self._apply_1d_operator(u_fn, coords, adjoint=False)

    @checked
    def apply_adjoint_operator(
        self,
        phi_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array:
        return self._apply_1d_operator(phi_fn, coords, adjoint=True)

    def nonlinear_flux_ibp(
        self,
        *,
        u_boundary: Array,
        phi_boundary: Array,
        boundary_normals: Array,
        u_volume: Array,
        phi_grad_volume: Array,
    ) -> NonlinearFluxIBP | None:
        if self.conservative_flux is None:
            return None
        flux_b = jnp.asarray(self.conservative_flux(jnp.asarray(u_boundary)))
        phi_b = jnp.asarray(phi_boundary)
        normals_arr = jnp.asarray(boundary_normals)
        if normals_arr.ndim < 1 or normals_arr.shape[-1] != 1:
            raise ValueError(
                f"OrderR1DGreenIdentity boundary_normals must end in 1; got {normals_arr.shape}."
            )
        if flux_b.ndim == phi_b.ndim - 1:
            flux_b = flux_b[..., None]
        normal_x = normals_arr[..., 0]
        if normal_x.ndim == phi_b.ndim - 1:
            normal_x = normal_x[..., None]
        b_dtype = jnp.result_type(phi_b.dtype, flux_b.dtype, normal_x.dtype)
        boundary_term = (
            phi_b.astype(b_dtype) * flux_b.astype(b_dtype) * normal_x.astype(b_dtype)
        )

        flux_v = jnp.asarray(self.conservative_flux(jnp.asarray(u_volume)))
        phi_grad = jnp.asarray(phi_grad_volume)
        if phi_grad.ndim == flux_v.ndim + 2 and phi_grad.shape[-2] == 1:
            dphi_dx = phi_grad[..., 0, :]
        elif phi_grad.ndim == flux_v.ndim + 1:
            dphi_dx = phi_grad
        elif phi_grad.ndim == flux_v.ndim:
            dphi_dx = phi_grad
        else:
            raise ValueError(
                f"phi_grad_volume shape {phi_grad.shape} is incompatible with "
                f"u_volume shape {flux_v.shape}."
            )
        if flux_v.ndim == dphi_dx.ndim - 1:
            flux_v = flux_v[..., None]
        v_dtype = jnp.result_type(dphi_dx.dtype, flux_v.dtype)
        volume_term = -dphi_dx.astype(v_dtype) * flux_v.astype(v_dtype)
        return NonlinearFluxIBP(
            boundary_integrand=boundary_term,
            volume_integrand=volume_term,
        )

    @checked
    def apply_conservative_flux_divergence(
        self,
        u_fn: Callable[[Array], Array],
        coords: Array,
        /,
    ) -> Array | None:
        if self.conservative_flux is None:
            return None
        flux = self.conservative_flux
        coords_arr = _validate_coords(coords, 1, "coords")

        def _flux_div_pt(x: Array) -> Array:
            return jax.jvp(
                lambda y: flux(u_fn(y)),
                (x,),
                (jnp.ones((1,), dtype=x.dtype),),
            )[1]

        return _eval_batched_point_fn(_flux_div_pt, coords_arr)


@final
class GreenIdentityCertificate(StrictModule, NonTrainableState):
    """Numerical verification certificate for one Green identity."""

    __strict_contract__ = True

    identity_id: str = eqx.field(static=True)
    defect: Float64[Scalar]
    relative_defect: Float64[Scalar]
    adjoint_residual_norm: Float64[Scalar]
    tolerance: float = eqx.field(static=True)
    certified: Bool[Scalar]
    certificate_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        identity_id: str,
        defect: Float64[Scalar],
        relative_defect: Float64[Scalar],
        adjoint_residual_norm: Float64[Scalar],
        tolerance: float,
        certified: Bool[Scalar],
        quadrature_fingerprint: str,
    ) -> None:
        ident = canonical_identifier(identity_id, "identity_id")
        quad_fp = canonical_identifier(quadrature_fingerprint, "quadrature_fingerprint")
        tol = finite_real_scalar(tolerance, "tolerance")
        if tol < 0.0:
            raise ValueError("tolerance must be nonnegative.")
        self.identity_id = ident
        self.defect = defect
        self.relative_defect = relative_defect
        self.adjoint_residual_norm = adjoint_residual_norm
        self.tolerance = tol
        self.certified = certified
        self.certificate_id = canonical_fingerprint(
            {
                "kind": "green-identity-certificate",
                "identity_id": ident,
                "tolerance": tol,
                "quadrature_fingerprint": quad_fp,
            }
        )


def _as_2d_test_values(values: Array, num_points: int, name: str, /) -> Array:
    if values.ndim == 1 and values.shape[0] == num_points:
        return values[:, None]
    if values.ndim == 2 and values.shape[0] == num_points:
        return values
    raise ValueError(
        f"{name} must have shape ({num_points},) or ({num_points}, num_tests); "
        f"got {values.shape}."
    )


def _validate_quadrature_arrays(
    spatial_dim: int,
    volume_coords: ArrayLike,
    volume_weights: ArrayLike,
    boundary_coords: ArrayLike,
    boundary_normals: ArrayLike,
    boundary_weights: ArrayLike,
) -> tuple[Array, Array, Array, Array, Array]:
    v_coords = _validate_coords(volume_coords, spatial_dim, "volume_coords")
    b_coords = _validate_coords(boundary_coords, spatial_dim, "boundary_coords")
    if v_coords.ndim != 2 or v_coords.shape[0] == 0:
        raise ValueError(
            "volume_coords must have shape (num_volume_points, spatial_dim)."
        )
    if b_coords.ndim != 2 or b_coords.shape[0] == 0:
        raise ValueError(
            "boundary_coords must have shape (num_boundary_points, spatial_dim)."
        )
    v_weights = jnp.asarray(volume_weights, dtype=jnp.float64)
    b_weights = jnp.asarray(boundary_weights, dtype=jnp.float64)
    if v_weights.shape != (v_coords.shape[0],):
        raise ValueError(
            f"volume_weights must have shape ({v_coords.shape[0]},); got {v_weights.shape}."
        )
    if b_weights.shape != (b_coords.shape[0],):
        raise ValueError(
            f"boundary_weights must have shape ({b_coords.shape[0]},); got {b_weights.shape}."
        )
    b_normals = _validate_normals(boundary_normals, (b_coords.shape[0],), spatial_dim)
    return v_coords, v_weights, b_coords, b_normals, b_weights


class _GreenQuadrature(NamedTuple):
    v_coords: Array
    v_weights: Array
    b_coords: Array
    b_normals: Array
    b_weights: Array


def _audit_linear_integrals(
    identity: AbstractGreenIdentity,
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    quad: _GreenQuadrature,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    frozendict[str, Array],
    frozendict[str, Array],
]:
    v_coords, v_weights, b_coords, b_normals, b_weights = quad
    qv = v_coords.shape[0]
    u_vol = _eval_batched_point_fn(u_fn, v_coords)
    if u_vol.shape != (qv,):
        raise ValueError(f"u_fn must return scalar values; got shape {u_vol.shape}.")
    phi_vol = _as_2d_test_values(_eval_batched_point_fn(phi_fn, v_coords), qv, "phi_fn")
    lu_vol = identity.apply_linear_operator(u_fn, v_coords)
    lstar_phi_vol = _as_2d_test_values(
        identity.apply_adjoint_operator(phi_fn, v_coords), qv, "L* phi"
    )
    lhs_dtype = jnp.result_type(
        v_weights.dtype, phi_vol.dtype, lu_vol.dtype, u_vol.dtype, lstar_phi_vol.dtype
    )
    vol_integrand = phi_vol.astype(lhs_dtype) * lu_vol.astype(lhs_dtype)[:, None] - (
        u_vol.astype(lhs_dtype)[:, None] * lstar_phi_vol.astype(lhs_dtype)
    )
    lhs = ein.contract("q,qm->m", v_weights.astype(lhs_dtype), vol_integrand)

    u_traces = identity.extract_cauchy_traces(u_fn, b_coords, b_normals)
    phi_traces = identity.extract_test_traces(phi_fn, b_coords, b_normals)
    concomitant = identity.boundary_bilinear(u_traces, phi_traces, b_normals, b_coords)
    if concomitant.ndim == 1:
        concomitant = concomitant[:, None]
    rhs_dtype = jnp.result_type(b_weights.dtype, concomitant.dtype)
    rhs = ein.contract(
        "q,qm->m", b_weights.astype(rhs_dtype), concomitant.astype(rhs_dtype)
    )
    return lhs, rhs, u_vol, phi_vol, lstar_phi_vol, u_traces, phi_traces


def _audit_flux_integrals(
    identity: AbstractGreenIdentity,
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    quad: _GreenQuadrature,
    u_vol: Array,
    phi_vol: Array,
    u_traces: frozendict[str, Array],
    phi_traces: frozendict[str, Array],
    lhs: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array]:
    v_coords, v_weights, b_coords, b_normals, b_weights = quad
    flux_div = identity.apply_conservative_flux_divergence(u_fn, v_coords)
    if flux_div is None:
        return lhs, rhs
    flux_lhs_dtype = jnp.result_type(
        lhs.dtype, v_weights.dtype, phi_vol.dtype, flux_div.dtype
    )
    flux_lhs = ein.contract(
        "q,qm->m",
        v_weights.astype(flux_lhs_dtype),
        phi_vol.astype(flux_lhs_dtype) * flux_div.astype(flux_lhs_dtype)[:, None],
    )
    lhs_out = lhs.astype(flux_lhs_dtype) + flux_lhs

    phi_grad_vol = _extract_ad_trace_for_label(
        phi_fn,
        v_coords,
        jnp.zeros_like(v_coords),
        "grad_u",
    )
    if phi_grad_vol.ndim == 2:
        phi_grad_vol = phi_grad_vol[:, :, None]
    phi_b_val = _normalize_trace_batch(phi_traces["u"], (b_coords.shape[0],), "u")
    ibp = identity.nonlinear_flux_ibp(
        u_boundary=u_traces["u"],
        phi_boundary=phi_b_val,
        boundary_normals=b_normals,
        u_volume=u_vol,
        phi_grad_volume=phi_grad_vol,
    )
    if ibp is None:
        raise RuntimeError(
            "Green identity reported a conservative flux divergence without IBP terms."
        )
    flux_rhs_dtype = jnp.result_type(
        rhs.dtype,
        b_weights.dtype,
        v_weights.dtype,
        ibp.boundary_integrand.dtype,
        ibp.volume_integrand.dtype,
    )
    rhs_out = (
        rhs.astype(flux_rhs_dtype)
        + ein.contract(
            "q,qm->m",
            b_weights.astype(flux_rhs_dtype),
            ibp.boundary_integrand.astype(flux_rhs_dtype),
        )
        + ein.contract(
            "q,qm->m",
            v_weights.astype(flux_rhs_dtype),
            ibp.volume_integrand.astype(flux_rhs_dtype),
        )
    )
    return lhs_out, rhs_out


def _green_audit_defect_metrics(
    lhs: Array,
    rhs: Array,
    adjoint_residual_norm: Array,
    tol: float,
    /,
) -> tuple[Array, Array, Array]:
    lhs_p, rhs_p = _promote_pair(lhs, rhs)
    defect = jnp.max(jnp.abs(lhs_p - rhs_p)).astype(jnp.float64).reshape(())
    scale = jnp.maximum(
        jnp.maximum(jnp.max(jnp.abs(lhs_p)), jnp.max(jnp.abs(rhs_p))),
        jnp.asarray(1.0, dtype=jnp.float64),
    ).astype(jnp.float64)
    relative_defect = (defect / scale).reshape(())
    finite = (
        jnp.all(jnp.isfinite(lhs_p))
        & jnp.all(jnp.isfinite(rhs_p))
        & jnp.isfinite(adjoint_residual_norm)
    )
    certified = (
        finite & (relative_defect <= jnp.asarray(tol, dtype=jnp.float64))
    ).reshape(())
    return defect, relative_defect, certified


@checked
def audit_green_identity(
    identity: AbstractGreenIdentity,
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    *,
    volume_coords: ArrayLike,
    volume_weights: ArrayLike,
    boundary_coords: ArrayLike,
    boundary_normals: ArrayLike,
    boundary_weights: ArrayLike,
    tolerance: float = 1e-10,
) -> GreenIdentityCertificate:
    """Independently verify ``int_Omega (phi L u - u L* phi) dx = int_{dOmega} J[u, phi].n ds``."""
    if identity.is_spacetime:
        raise TypeError(
            f"audit_green_identity does not support space-time identity "
            f"{type(identity).__name__}; use audit_evolution_green_identity instead."
        )
    tol = finite_real_scalar(tolerance, "tolerance")
    if tol < 0.0:
        raise ValueError("tolerance must be nonnegative.")

    quad = _GreenQuadrature(
        *_validate_quadrature_arrays(
            identity.spatial_dim,
            volume_coords,
            volume_weights,
            boundary_coords,
            boundary_normals,
            boundary_weights,
        )
    )
    lhs, rhs, u_vol, phi_vol, lstar_phi_vol, u_traces, phi_traces = (
        _audit_linear_integrals(identity, u_fn, phi_fn, quad)
    )
    lhs, rhs = _audit_flux_integrals(
        identity, u_fn, phi_fn, quad, u_vol, phi_vol, u_traces, phi_traces, lhs, rhs
    )
    adjoint_l2 = jnp.sqrt(
        jnp.sum(
            jnp.abs(quad.v_weights)[:, None] * (jnp.abs(lstar_phi_vol) ** 2),
            axis=0,
        )
    )
    adjoint_residual_norm = jnp.max(adjoint_l2).astype(jnp.float64).reshape(())
    defect, relative_defect, certified = _green_audit_defect_metrics(
        lhs, rhs, adjoint_residual_norm, tol
    )
    quad_fp = canonical_fingerprint(
        {
            "volume": array_tree_fingerprint((quad.v_coords, quad.v_weights)),
            "boundary": array_tree_fingerprint(
                (quad.b_coords, quad.b_normals, quad.b_weights)
            ),
        }
    )
    return GreenIdentityCertificate(
        identity_id=identity.identity_id,
        defect=defect,
        relative_defect=relative_defect,
        adjoint_residual_norm=adjoint_residual_norm,
        tolerance=tol,
        certified=certified,
        quadrature_fingerprint=quad_fp,
    )


__all__ = [
    "AbstractGreenIdentity",
    "BiharmonicGreenIdentity",
    "BoundaryPartition",
    "BoundaryTraceKind",
    "EllipticGreenIdentity",
    "GreenIdentityCertificate",
    "NonlinearFluxIBP",
    "OrderR1DGreenIdentity",
    "TraceComponent",
    "audit_green_identity",
]
