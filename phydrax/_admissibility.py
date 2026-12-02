#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
import re
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntFlag
from functools import lru_cache, partial
from numbers import Real
from types import MappingProxyType
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.custom_derivatives import SymbolicZero
from jax.typing import ArrayLike

from ._differentiation import DERIVATIVE_UNSUPPORTED
from ._dtype_names import inexact_result_type
from ._fingerprint import canonical_fingerprint
from ._strict import StrictModule
from ._trainable import NonTrainableState
from ._validation import canonical_identifier
from .diagnostics import Diagnostic, DiagnosticSeverity
from .typing import checked, parse
from .units._unit import UnitDefinition


class AdmissibilityReason(IntFlag):
    """Reason bits shared by every fail-closed model-admission contract."""

    NONE = 0
    NONFINITE = 1 << 0
    OUTSIDE_SUPPORT = 1 << 1
    UNCERTAINTY_UNRESOLVED = 1 << 2
    CAPACITY_INSUFFICIENT = 1 << 3
    TRANSITION_NOT_ACCEPTED_BOUNDARY = 1 << 4


DOMAIN_REASON_SHIFT = 8


DerivativeFailureMode: TypeAlias = Literal["status", "error"]


def _refuse_invalid_tangent(tangent: Array, invalid: Array, message: str, /) -> Array:
    """Identity on `tangent` that raises when `invalid`, in either direction.

    A check applied directly to a tangent is dead code once reverse mode
    transposes the linear map: the transposed program never evaluates it and
    silently returns zero cotangents. The forward check stays on the tangent;
    the identity is additionally owned as a linear solve whose transpose
    applies the same check to the cotangent, so reverse derivatives are
    refused as well. Primal values never pass through either check.
    """

    def identity(matvec: Callable[[Array], Array], right: Array, /) -> Array:
        del matvec
        return right

    def refuse(matvec: Callable[[Array], Array], right: Array, /) -> Array:
        del matvec
        return eqx.error_if(right, invalid, message)

    return jax.lax.custom_linear_solve(
        lambda vector: vector,
        eqx.error_if(tangent, invalid, message),
        identity,
        transpose_solve=refuse,
    )


@partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def _guard_derivative_leaf(
    value: Array,
    dependency: Array,
    valid: Array,
    failure: DerivativeFailureMode,
    message: str,
    /,
) -> Array:
    del dependency, valid, failure, message
    return value


@_guard_derivative_leaf.defjvp
def _guard_derivative_leaf_jvp(
    failure: DerivativeFailureMode,
    message: str,
    primals: tuple[Array, Array, Array],
    tangents: tuple[Array, Array, Array],
) -> tuple[Array, Array]:
    value, dependency, valid = primals
    value_tangent, dependency_tangent, _ = tangents
    valid_ = jnp.asarray(valid, dtype=jnp.bool_)
    if failure == "error":
        value_tangent = _refuse_invalid_tangent(value_tangent, ~jnp.all(valid_), message)
    else:
        # The scales are guarded primal coefficients carried by the value and the
        # dependencies. Reverse mode keeps them as residuals of its linear map,
        # so an enclosing derivative of a cotangent differentiates them and is
        # poisoned too; on valid input their derivatives are exact zeros.
        # The carrier takes the value's real dtype explicitly: the dependency is
        # one scalar shared by every leaf and may differ in precision, which
        # strict promotion refuses to add implicitly.
        real_value = jnp.real(value)
        carrier = jnp.asarray(dependency, dtype=real_value.dtype) + jnp.sum(real_value)
        dtype = value_tangent.dtype
        nan = jnp.asarray(jnp.nan, dtype=dtype)

        def scale(accepted: float) -> Array:
            factor = jnp.where(valid_, jnp.asarray(accepted, dtype=dtype), nan)
            return _guard_derivative_leaf(factor, carrier, valid, failure, message)

        value_tangent = scale(1.0) * value_tangent + scale(0.0) * jnp.asarray(
            dependency_tangent, dtype=dtype
        )
    # Both outputs stay guarded so every derivative order re-applies the guard:
    # an enclosing JVP (the outer pass of a nested or mixed derivative)
    # differentiates these outputs, not the unguarded primal and tangent.
    return (
        _guard_derivative_leaf(value, dependency, valid, failure, message),
        _guard_derivative_leaf(value_tangent, dependency, valid, failure, message),
    )


def guard_derivative_validity(
    tree: Any,
    valid: ArrayLike,
    /,
    *,
    dependencies: Any = (),
    failure: DerivativeFailureMode = "status",
    message: str = "Derivative is invalid for the accepted primal result.",
) -> Any:
    """Keep a primal inspectable while poisoning or rejecting invalid derivatives.

    When ``valid`` is false, every derivative of ``tree`` through its values or
    through ``dependencies`` is NaN (``failure="status"``) or fails at run time
    through ``eqx.error_if`` (``failure="error"``). This holds in forward and
    reverse mode and at every order and composition, including outputs whose
    lower-order tangents are constant. On valid input the guard is the identity
    for primals and derivatives of every order.
    """
    failure = parse(failure, DerivativeFailureMode, "failure")
    message_ = str(message).strip()
    if not message_:
        raise ValueError("Derivative failure message must be non-empty.")
    valid_ = jnp.asarray(valid, dtype=jnp.bool_)
    dependency_leaves = tuple(
        leaf for leaf in jax.tree.leaves(dependencies) if eqx.is_inexact_array(leaf)
    )
    # Match the first summand so mixed-precision promotion and reduction order
    # stay unchanged. An empty dependency has no precision role.
    dependency_dtype = (
        jnp.finfo(dependency_leaves[0].dtype).dtype if dependency_leaves else jnp.float32
    )
    dependency = sum(
        (jnp.sum(jnp.real(leaf)) for leaf in dependency_leaves),
        start=jnp.zeros((), dtype=dependency_dtype),
    )
    return jax.tree.map(
        lambda leaf: (
            _guard_derivative_leaf(
                leaf,
                dependency,
                valid_,
                failure,
                message_,
            )
            if eqx.is_inexact_array(leaf)
            else leaf
        ),
        tree,
    )


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _refuse_dependency_leaf(
    value: Array,
    dependencies: tuple[Array, ...],
    message: str,
    /,
) -> Array:
    del dependencies, message
    return value


def _refuse_dependency_leaf_jvp(
    message: str,
    primals: tuple[Array, tuple[Array, ...]],
    tangents: tuple[Any, tuple[Any, ...]],
) -> tuple[Array, Array]:
    value, dependencies = primals
    value_tangent, dependency_tangents = tangents
    # Symbolic zeros identify, at trace time, exactly the dependencies that are
    # not being differentiated; any other tangent is a refused derivative request.
    if not all(isinstance(tangent, SymbolicZero) for tangent in dependency_tangents):
        raise ValueError(message)
    if isinstance(value_tangent, SymbolicZero):
        value_tangent = jnp.zeros_like(value)
    # Both outputs stay wrapped so every derivative order re-checks the refused
    # dependencies: an enclosing JVP (e.g. the outer pass of a mixed second
    # derivative) differentiates these outputs, not the unwrapped primal.
    return (
        _refuse_dependency_leaf(value, dependencies, message),
        _refuse_dependency_leaf(value_tangent, dependencies, message),
    )


_refuse_dependency_leaf.defjvp(_refuse_dependency_leaf_jvp, symbolic_zeros=True)


def refuse_derivative_dependencies(
    tree: Any,
    dependencies: Any,
    /,
    *,
    message: str,
) -> Any:
    """Keep `tree` differentiable while statically refusing derivatives through `dependencies`.

    A JVP, VJP, or gradient in which any inexact dependency leaf carries a
    tangent raises `ValueError` at trace time; the message starts with
    `DERIVATIVE_UNSUPPORTED`. The check applies at every derivative order:
    mixed higher derivatives (for example a gradient in a refused dependency of
    a gradient in an admitted input) are refused as well. Primal values and
    derivatives of `tree` through its other inputs, of any order, are
    unchanged. Owners use this for arguments they do not admit, where a stopped
    route would otherwise return a silent zero.

    `dependencies` must be the owner's raw inputs (array leaves received from
    the caller). A dependency that has passed through a `custom_vjp` together
    with a differentiated input carries an instantiated zero tangent and is
    refused conservatively; closures are not inspected, so array leaves
    captured only inside a callable are not refused.
    """
    message_ = str(message).strip()
    if not message_:
        raise ValueError("Derivative refusal message must be non-empty.")
    refused = tuple(
        leaf for leaf in jax.tree.leaves(dependencies) if eqx.is_inexact_array(leaf)
    )
    if not refused:
        return tree
    text = f"{DERIVATIVE_UNSUPPORTED}: {message_}"
    return jax.tree.map(
        lambda leaf: (
            _refuse_dependency_leaf(leaf, refused, text)
            if eqx.is_inexact_array(leaf)
            else leaf
        ),
        tree,
    )


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _first_order_leaf(
    value: Array, dependencies: tuple[Array, ...], message: str, /
) -> Array:
    del dependencies, message
    return value


def _first_order_leaf_jvp(
    message: str,
    primals: tuple[Array, tuple[Array, ...]],
    tangents: tuple[Any, tuple[Any, ...]],
) -> tuple[Array, Array]:
    value, dependencies = primals
    value_tangent, _ = tangents
    if isinstance(value_tangent, SymbolicZero):
        value_tangent = jnp.zeros_like(value)
    # A guarded coefficient survives transposition into first-order
    # cotangents. Guarding only the tangent would lose the refusal on VJP.
    coefficient = _refuse_dependency_leaf(jnp.ones_like(value), dependencies, message)
    return _first_order_leaf(value, dependencies, message), coefficient * value_tangent


_first_order_leaf.defjvp(_first_order_leaf_jvp, symbolic_zeros=True)


def first_order_only(tree: Any, /, *, message: str) -> Any:
    """Preserve raw input values and first derivatives; refuse nested AD.

    Owners apply this identity carrier to all raw inexact inputs before their
    first-order-only numerical route. Every first-order tangent is multiplied
    by an identity coefficient whose dependence on all raw inputs is refused.
    The coefficient survives reverse-mode transposition, so differentiating
    either a tangent or a cotangent raises ``DERIVATIVE_UNSUPPORTED`` at trace
    time, including mixed derivatives between different input leaves.
    Static metadata and non-inexact leaves pass through unchanged.
    """
    message_ = str(message).strip()
    if not message_:
        raise ValueError("Derivative refusal message must be non-empty.")
    dependencies = tuple(
        leaf for leaf in jax.tree.leaves(tree) if eqx.is_inexact_array(leaf)
    )
    text = f"{DERIVATIVE_UNSUPPORTED}: {message_}"
    return jax.tree.map(
        lambda leaf: (
            _first_order_leaf(leaf, dependencies, text)
            if eqx.is_inexact_array(leaf)
            else leaf
        ),
        tree,
    )


class AdmissibilityHeader(StrictModule, NonTrainableState):
    """Minimal JAX-native evidence shared by independently owned models.

    ``margin`` is nonnegative inside the declared support. Nonfinite margins are
    normalized to ``-inf`` and receive the common nonfinite reason bit. Runtime
    values remain dynamic leaves; the static identifiers name the physical model
    and the evidence policy rather than a particular numerical evaluation.
    """

    eligible: Array
    margin: Array
    reason_bits: Array
    model_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        margin: ArrayLike,
        reason_bits: ArrayLike,
        model_id: str,
        evidence_id: str,
        /,
    ) -> None:
        margin_ = jnp.asarray(margin)
        if not jnp.issubdtype(margin_.dtype, jnp.inexact):
            margin_ = margin_.astype(jnp.float64)
        reasons = jnp.asarray(reason_bits, dtype=jnp.uint32)
        if reasons.shape != margin_.shape:
            raise ValueError("Admissibility margin and reason bits must share a shape.")
        finite = jnp.isfinite(margin_)
        normalized_margin = jnp.where(finite, margin_, -jnp.inf)
        normalized_reasons = jnp.where(
            finite,
            reasons,
            reasons | jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
        )
        self.eligible = (normalized_margin >= 0.0) & (normalized_reasons == 0)
        self.margin = normalized_margin
        self.reason_bits = normalized_reasons
        self.model_id = canonical_identifier(model_id, "model_id")
        self.evidence_id = canonical_identifier(evidence_id, "evidence_id")

    @property
    def globally_eligible(self) -> Array:
        """Return the scalar conjunction over every represented region."""

        return jnp.all(self.eligible)


class AdmissibilityTransitionRequest(StrictModule, NonTrainableState):
    """Pure request for a host-authorized model transition between accepted steps."""

    region_mask: Array
    requested_epoch: Array
    evidence: AdmissibilityHeader
    current_model_id: str = eqx.field(static=True)
    target_model_id: str = eqx.field(static=True)
    request_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        region_mask: ArrayLike,
        requested_epoch: ArrayLike,
        evidence: AdmissibilityHeader,
        current_model_id: str,
        target_model_id: str,
        /,
    ) -> None:
        region = jnp.asarray(region_mask, dtype=jnp.bool_)
        epoch = jnp.asarray(requested_epoch, dtype=jnp.int32)
        if epoch.shape != ():
            raise ValueError("requested_epoch must be scalar.")
        if region.shape != evidence.eligible.shape:
            raise ValueError("Transition region and evidence must share a shape.")
        current = canonical_identifier(current_model_id, "current_model_id")
        target = canonical_identifier(target_model_id, "target_model_id")
        if current == target:
            raise ValueError("A transition request must change the physical model.")
        self.region_mask = region
        self.requested_epoch = epoch
        self.evidence = evidence
        self.current_model_id = current
        self.target_model_id = target
        self.request_id = canonical_fingerprint(
            {
                "kind": "admissibility-transition-request",
                "current_model": current,
                "target_model": target,
                "evidence": evidence.evidence_id,
            }
        )


def reason_bits_where(
    predicate: ArrayLike,
    reason: AdmissibilityReason | int,
    /,
) -> Array:
    """Encode ``reason`` where a required predicate is false."""

    value = jnp.asarray(predicate, dtype=jnp.bool_)
    return jnp.where(
        value,
        jnp.asarray(0, dtype=jnp.uint32),
        jnp.asarray(int(reason), dtype=jnp.uint32),
    )


def combine_admissibility(
    evidence: Sequence[AdmissibilityHeader],
    model_id: str,
    /,
    *,
    evidence_id: str | None = None,
) -> AdmissibilityHeader:
    """Conjoin compatible evidence without erasing margins or failure reasons."""

    values = tuple(evidence)
    if not values:
        raise ValueError("At least one admissibility header is required.")
    if any(not isinstance(value, AdmissibilityHeader) for value in values):
        raise TypeError("Every evidence item must be AdmissibilityHeader.")
    shape = values[0].margin.shape
    if any(value.margin.shape != shape for value in values[1:]):
        raise ValueError("Combined admissibility headers must share a shape.")
    margin = jnp.minimum.reduce(jnp.stack(tuple(value.margin for value in values)))
    reasons = jnp.bitwise_or.reduce(
        jnp.stack(tuple(value.reason_bits for value in values)), axis=0
    )
    identity = (
        canonical_fingerprint(
            {
                "kind": "combined-admissibility",
                "model": canonical_identifier(model_id, "model_id"),
                "evidence": tuple(value.evidence_id for value in values),
            }
        )
        if evidence_id is None
        else canonical_identifier(evidence_id, "evidence_id")
    )
    return AdmissibilityHeader(margin, reasons, model_id, identity)


# ---------------------------------------------------------------------------
# Zero-overhead non-smoothness switch auditing primitives
# ---------------------------------------------------------------------------

type SwitchSmoothness = Literal["jump", "kink", "c1", "smooth"]

_SWITCH_OWNER_PATTERN = re.compile(r"^[a-z_][a-z0-9_]*(?:\.[a-z0-9_]+)+$")
_SWITCH_COLLECTOR: ContextVar[list[SwitchSiteRecord] | None] = ContextVar(
    "_phydrax_switch_collector", default=None
)
_SWITCH_OVERRIDES: ContextVar[Mapping[str, bool] | None] = ContextVar(
    "_phydrax_switch_overrides", default=None
)
_POISON_DOMAIN_GUARDS: ContextVar[bool] = ContextVar(
    "_phydrax_poison_domain_guards", default=False
)


@lru_cache(maxsize=4096)
def _validate_switch_owner_str(owner: str, /) -> str:
    if _SWITCH_OWNER_PATTERN.fullmatch(owner) is None:
        raise ValueError(
            f"Switch owner {owner!r} must be a dotted lowercase identifier "
            "matching ^[a-z_][a-z0-9_]*(?:\\.[a-z0-9_]+)+$."
        )
    return owner


def _validate_switch_owner(owner: object, /) -> str:
    if not isinstance(owner, str):
        raise TypeError("Switch owner must be a string.")
    return _validate_switch_owner_str(owner)


def _nonempty_text(value: object, name: str, /) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string.")
    return stripped


def _optional_text_note(value: object, name: str, /) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    return value.strip()


@final
class SwitchDeclaration(StrictModule, NonTrainableState):
    """Static declaration of one named branch or non-smooth switch site."""

    __strict_contract__ = True

    owner: str = eqx.field(static=True)
    indicator_description: str = eqx.field(static=True)
    unit: UnitDefinition | None = eqx.field(static=True)
    smoothness: SwitchSmoothness = eqx.field(static=True)
    route_note: str = eqx.field(static=True)
    declaration_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        owner: str,
        indicator_description: str,
        unit: UnitDefinition | None = None,
        smoothness: SwitchSmoothness = "kink",
        route_note: str = "",
    ) -> None:
        owner_ = _validate_switch_owner(owner)
        description_ = _nonempty_text(indicator_description, "indicator_description")
        smoothness_ = parse(smoothness, SwitchSmoothness, "smoothness")
        route_note_ = _optional_text_note(route_note, "route_note")
        self.owner = owner_
        self.indicator_description = description_
        self.unit = unit
        self.smoothness = smoothness_
        self.route_note = route_note_
        self.declaration_id = canonical_fingerprint(
            {
                "kind": "switch-declaration",
                "owner": owner_,
                "indicator_description": description_,
                "unit": None if unit is None else unit.unit_id,
                "smoothness": smoothness_,
                "route_note": route_note_,
            }
        )


@final
@dataclass(frozen=True, slots=True)
class SwitchSiteRecord:
    """Host-side audit record captured for one dynamic switch evaluation."""

    owner: str
    operation: str
    traced: bool
    indicator_min_abs: float | None
    resolution: float | None
    crossed_threshold: bool | None
    selected_true_fraction: float | None


@contextmanager
def collect_switches() -> Generator[list[SwitchSiteRecord], None, None]:
    """Collect audit records for every named switch executed inside this block."""
    records: list[SwitchSiteRecord] = []
    token = _SWITCH_COLLECTOR.set(records)
    try:
        yield records
    finally:
        _SWITCH_COLLECTOR.reset(token)


@contextmanager
def force_switch_branch(overrides: Mapping[str, bool]) -> Generator[None, None, None]:
    """Force named switches to take a constant boolean branch inside this block."""
    if not isinstance(overrides, Mapping):
        raise TypeError("overrides must be a mapping from switch owner to bool.")
    normalized: dict[str, bool] = {}
    existing = _SWITCH_OVERRIDES.get()
    if existing is not None:
        normalized.update(existing)
    for owner, forced in overrides.items():
        owner_ = _validate_switch_owner(owner)
        if not isinstance(forced, bool):
            raise TypeError(f"Switch override for {owner_!r} must be a bool.")
        normalized[owner_] = forced
    token = _SWITCH_OVERRIDES.set(MappingProxyType(normalized))
    try:
        yield
    finally:
        _SWITCH_OVERRIDES.reset(token)


@contextmanager
def poison_domain_guards() -> Generator[None, None, None]:
    """Replace every ``domain_guard`` fallback with NaN inside this block."""
    token = _POISON_DOMAIN_GUARDS.set(True)
    try:
        yield
    finally:
        _POISON_DOMAIN_GUARDS.reset(token)


def _is_traced(value: object, /) -> bool:
    return isinstance(value, jax.core.Tracer)


def _extract_resolution(
    resolution_val: ArrayLike | None, /
) -> tuple[np.ndarray | None, float | None]:
    if resolution_val is None:
        return None, None
    res_np = np.asarray(resolution_val, dtype=np.float64)
    if res_np.size == 0:
        return None, None
    if bool(np.any(~np.isfinite(res_np) | (res_np < 0.0))):
        raise ValueError("Switch resolution must be finite and nonnegative.")
    return res_np, float(np.max(res_np))


def _extract_indicator_stats(
    indicator_val: ArrayLike | None,
    res_np: np.ndarray | None,
    /,
) -> tuple[float | None, bool | None]:
    if indicator_val is None:
        return None, None
    ind_abs = np.abs(np.asarray(indicator_val))
    if ind_abs.size == 0:
        return None, None
    threshold: float | np.ndarray = 0.0 if res_np is None else res_np
    return float(np.min(ind_abs)), bool(np.any(ind_abs <= threshold))


def _resolve_lazy_array(
    value: ArrayLike | Callable[[], ArrayLike] | None, /
) -> ArrayLike | None:
    if isinstance(value, Callable):
        return value()
    return value


def _record_switch_site(
    collector: list[SwitchSiteRecord],
    owner: str,
    operation: str,
    condition: ArrayLike,
    *,
    operands: tuple[ArrayLike, ...] = (),
    indicator: ArrayLike | Callable[[], ArrayLike] | None = None,
    resolution: ArrayLike | Callable[[], ArrayLike] | None = None,
) -> None:
    indicator_val = _resolve_lazy_array(indicator)
    resolution_val = _resolve_lazy_array(resolution)
    checked_values = (condition, *operands, indicator_val, resolution_val)
    if any(value is not None and _is_traced(value) for value in checked_values):
        collector.append(
            SwitchSiteRecord(
                owner=owner,
                operation=operation,
                traced=True,
                indicator_min_abs=None,
                resolution=None,
                crossed_threshold=None,
                selected_true_fraction=None,
            )
        )
        return
    cond_np = np.asarray(condition, dtype=np.bool_)
    selected_true_fraction = (
        None if cond_np.size == 0 else float(np.mean(cond_np.astype(np.float64)))
    )
    res_np, resolution_scalar = _extract_resolution(resolution_val)
    indicator_min_abs, crossed_threshold = _extract_indicator_stats(indicator_val, res_np)
    collector.append(
        SwitchSiteRecord(
            owner=owner,
            operation=operation,
            traced=False,
            indicator_min_abs=indicator_min_abs,
            resolution=resolution_scalar,
            crossed_threshold=crossed_threshold,
            selected_true_fraction=selected_true_fraction,
        )
    )


def switch_where(
    owner: str,
    condition: ArrayLike,
    on_true: ArrayLike,
    on_false: ArrayLike,
    /,
    *,
    indicator: ArrayLike | Callable[[], ArrayLike] | None = None,
    resolution: ArrayLike | Callable[[], ArrayLike] | None = None,
) -> Array:
    """Named auditable conditional select with zero overhead outside audit contexts."""
    owner_ = _validate_switch_owner(owner)
    overrides = _SWITCH_OVERRIDES.get()
    collector = _SWITCH_COLLECTOR.get()
    forced_flag = None if overrides is None else overrides.get(owner_)
    if forced_flag is None and collector is None:
        return jnp.where(condition, on_true, on_false)
    cond_bool = jnp.asarray(condition, dtype=jnp.bool_)
    effective = (
        cond_bool
        if forced_flag is None
        else jnp.broadcast_to(jnp.asarray(forced_flag, dtype=jnp.bool_), cond_bool.shape)
    )
    if collector is not None:
        _record_switch_site(
            collector,
            owner_,
            "where",
            effective,
            operands=(condition, on_true, on_false),
            indicator=indicator,
            resolution=resolution,
        )
    return jnp.where(effective, on_true, on_false)


def switch_maximum(
    owner: str,
    x: ArrayLike,
    y: ArrayLike,
    /,
    *,
    resolution: ArrayLike | Callable[[], ArrayLike] | None = None,
) -> Array:
    """Named auditable elementwise maximum with zero overhead outside audit contexts."""
    owner_ = _validate_switch_owner(owner)
    overrides = _SWITCH_OVERRIDES.get()
    collector = _SWITCH_COLLECTOR.get()
    if overrides is None and collector is None:
        return jnp.maximum(x, y)
    if overrides is not None and owner_ in overrides:
        shape = jnp.broadcast_shapes(np.shape(x), np.shape(y))
        forced = jnp.broadcast_to(jnp.asarray(overrides[owner_], dtype=jnp.bool_), shape)
        if collector is not None:
            _record_switch_site(
                collector,
                owner_,
                "maximum",
                forced,
                operands=(x, y),
                indicator=lambda: jnp.subtract(x, y),
                resolution=resolution,
            )
        return jnp.where(forced, x, y)
    if collector is not None:
        _record_switch_site(
            collector,
            owner_,
            "maximum",
            jnp.greater_equal(x, y),
            operands=(x, y),
            indicator=lambda: jnp.subtract(x, y),
            resolution=resolution,
        )
    return jnp.maximum(x, y)


def switch_minimum(
    owner: str,
    x: ArrayLike,
    y: ArrayLike,
    /,
    *,
    resolution: ArrayLike | Callable[[], ArrayLike] | None = None,
) -> Array:
    """Named auditable elementwise minimum with zero overhead outside audit contexts."""
    owner_ = _validate_switch_owner(owner)
    overrides = _SWITCH_OVERRIDES.get()
    collector = _SWITCH_COLLECTOR.get()
    if overrides is None and collector is None:
        return jnp.minimum(x, y)
    if overrides is not None and owner_ in overrides:
        shape = jnp.broadcast_shapes(np.shape(x), np.shape(y))
        forced = jnp.broadcast_to(jnp.asarray(overrides[owner_], dtype=jnp.bool_), shape)
        if collector is not None:
            _record_switch_site(
                collector,
                owner_,
                "minimum",
                forced,
                operands=(x, y),
                indicator=lambda: jnp.subtract(y, x),
                resolution=resolution,
            )
        return jnp.where(forced, x, y)
    if collector is not None:
        _record_switch_site(
            collector,
            owner_,
            "minimum",
            jnp.less_equal(x, y),
            operands=(x, y),
            indicator=lambda: jnp.subtract(y, x),
            resolution=resolution,
        )
    return jnp.minimum(x, y)


def switch_clip(
    owner: str,
    x: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    /,
    *,
    resolution: ArrayLike | Callable[[], ArrayLike] | None = None,
) -> Array:
    """Named auditable interval clip with zero overhead outside audit contexts."""
    owner_ = _validate_switch_owner(owner)
    overrides = _SWITCH_OVERRIDES.get()
    collector = _SWITCH_COLLECTOR.get()
    if overrides is None and collector is None:
        return jnp.clip(x, lower, upper)
    if overrides is not None and owner_ in overrides:
        shape = jnp.broadcast_shapes(np.shape(x), np.shape(lower), np.shape(upper))
        forced_flag = overrides[owner_]
        forced = jnp.broadcast_to(jnp.asarray(forced_flag, dtype=jnp.bool_), shape)
        if collector is not None:
            _record_switch_site(
                collector,
                owner_,
                "clip",
                forced,
                operands=(x, lower, upper),
                indicator=lambda: jnp.minimum(
                    jnp.subtract(x, lower), jnp.subtract(upper, x)
                ),
                resolution=resolution,
            )
        dtype = jnp.result_type(x, lower, upper)
        x_cast = jnp.asarray(x, dtype=dtype)
        lower_cast = jnp.asarray(lower, dtype=dtype)
        upper_cast = jnp.asarray(upper, dtype=dtype)
        if forced_flag:
            return jnp.where(forced, x_cast, jnp.clip(x_cast, lower_cast, upper_cast))
        clamped = jnp.where(
            jnp.abs(x_cast - lower_cast) <= jnp.abs(upper_cast - x_cast),
            lower_cast,
            upper_cast,
        )
        return jnp.where(forced, x_cast, clamped)
    if collector is not None:
        cond = jnp.greater_equal(x, lower) & jnp.less_equal(x, upper)
        _record_switch_site(
            collector,
            owner_,
            "clip",
            cond,
            operands=(x, lower, upper),
            indicator=lambda: jnp.minimum(jnp.subtract(x, lower), jnp.subtract(upper, x)),
            resolution=resolution,
        )
    return jnp.clip(x, lower, upper)


def switch_abs(
    owner: str,
    x: ArrayLike,
    /,
    *,
    resolution: ArrayLike | Callable[[], ArrayLike] | None = None,
) -> Array:
    """Named auditable absolute value with zero overhead outside audit contexts."""
    owner_ = _validate_switch_owner(owner)
    overrides = _SWITCH_OVERRIDES.get()
    collector = _SWITCH_COLLECTOR.get()
    if overrides is None and collector is None:
        return jnp.abs(x)
    x_arr = jnp.asarray(x)
    if overrides is not None and owner_ in overrides:
        forced = jnp.broadcast_to(
            jnp.asarray(overrides[owner_], dtype=jnp.bool_), x_arr.shape
        )
        if collector is not None:
            _record_switch_site(
                collector,
                owner_,
                "abs",
                forced,
                operands=(x,),
                indicator=x_arr,
                resolution=resolution,
            )
        return jnp.where(forced, x_arr, -x_arr)
    if collector is not None:
        real_x = jnp.real(x_arr) if jnp.iscomplexobj(x_arr) else x_arr
        cond = real_x >= jnp.asarray(0, dtype=real_x.dtype)
        _record_switch_site(
            collector,
            owner_,
            "abs",
            cond,
            operands=(x,),
            indicator=x_arr,
            resolution=resolution,
        )
    return jnp.abs(x_arr)


def domain_guard(
    safe_mask: ArrayLike,
    value: ArrayLike,
    fallback: ArrayLike,
    /,
) -> Array:
    """Guard an interior-domain expression against an unreachable fallback branch.

    Outside ``poison_domain_guards()``, this executes bare ``jnp.where`` with
    zero overhead. Inside ``poison_domain_guards()``, ``fallback`` is replaced
    with ``NaN`` so any execution that touches the fallback branch surfaces
    immediately.
    """
    if not _POISON_DOMAIN_GUARDS.get():
        return jnp.where(safe_mask, value, fallback)
    dtype = jnp.result_type(value, fallback)
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
    value_arr = jnp.asarray(value, dtype=dtype)
    poisoned = jnp.full(np.shape(fallback), jnp.nan, dtype=dtype)
    return jnp.where(safe_mask, value_arr, poisoned)


def _scaled_sq_norm(x_arr: Array, axis: int, keepdims: bool, /) -> tuple[Array, Array]:
    real_dtype = jnp.finfo(x_arr.dtype).dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    is_complex = jnp.issubdtype(x_arr.dtype, jnp.complexfloating)
    if is_complex:
        re = jnp.real(x_arr)
        im = jnp.imag(x_arr)
        mag = jnp.maximum(jnp.abs(re), jnp.abs(im))
    else:
        mag = jnp.abs(x_arr)
    raw_scale_keep = jax.lax.stop_gradient(
        jnp.max(mag, axis=axis, keepdims=True, initial=zero)
    )
    scale_valid = (raw_scale_keep > zero) & jnp.isfinite(raw_scale_keep)
    safe_scale_keep = jnp.where(scale_valid, raw_scale_keep, one)
    if is_complex:
        re_s = jnp.real(x_arr) / safe_scale_keep
        im_s = jnp.imag(x_arr) / safe_scale_keep
        sq_norm = jnp.sum(re_s * re_s + im_s * im_s, axis=axis, keepdims=keepdims)
    else:
        scaled = x_arr / safe_scale_keep
        sq_norm = jnp.sum(scaled * scaled, axis=axis, keepdims=keepdims)
    safe_scale = safe_scale_keep if keepdims else jnp.squeeze(safe_scale_keep, axis=axis)
    return safe_scale, sq_norm


def safe_norm(
    x: ArrayLike,
    /,
    *,
    axis: int = -1,
    keepdims: bool = False,
    owner: str | None = None,
) -> Array:
    """Double-where Euclidean norm with exact zero value and zero derivative at zero."""
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an int.")
    if not isinstance(keepdims, bool):
        raise TypeError("keepdims must be a bool.")
    owner_ = None if owner is None else _validate_switch_owner(owner)
    x_arr = jnp.asarray(x)
    if not jnp.issubdtype(x_arr.dtype, jnp.inexact):
        x_arr = x_arr.astype(inexact_result_type(x_arr))
    safe_scale, sq_norm = _scaled_sq_norm(x_arr, axis, keepdims)
    real_dtype = sq_norm.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    nonzero = sq_norm != zero
    safe_sq = jnp.where(nonzero, sq_norm, one)
    norm_val = jnp.where(nonzero, safe_scale * jnp.sqrt(safe_sq), zero)
    if owner_ is None:
        return norm_val
    overrides = _SWITCH_OVERRIDES.get()
    collector = _SWITCH_COLLECTOR.get()
    if overrides is None and collector is None:
        return norm_val
    effective_nonzero = (
        jnp.broadcast_to(jnp.asarray(overrides[owner_], dtype=jnp.bool_), sq_norm.shape)
        if overrides is not None and owner_ in overrides
        else nonzero
    )
    result = jnp.where(effective_nonzero, norm_val, zero)
    if collector is not None:
        _record_switch_site(
            collector,
            owner_,
            "safe_norm",
            effective_nonzero,
            operands=(x,),
            indicator=result,
        )
    return result


def static_select(
    mask: ArrayLike,
    on_true: ArrayLike,
    on_false: ArrayLike,
    /,
) -> Array:
    """Structurally static selection excluded from dynamic non-smooth switch audits."""
    return jnp.where(mask, on_true, on_false)


def without_slope(
    value: ArrayLike,
    mask: ArrayLike,
    /,
    *,
    message: str = "Derivative is undefined on singular set.",
) -> Array:
    """Keep primal values unchanged while poisoning derivatives to NaN on ``mask``."""
    value_ = jnp.asarray(value)
    mask_ = jnp.asarray(mask, dtype=jnp.bool_)
    if jnp.broadcast_shapes(value_.shape, mask_.shape) != value_.shape:
        raise ValueError(
            f"without_slope mask shape {mask_.shape} cannot broadcast to "
            f"value shape {value_.shape}."
        )
    guarded: Array = guard_derivative_validity(
        value_, ~mask_, failure="status", message=message
    )
    return guarded


# ---------------------------------------------------------------------------
# Device-traceable RegimeWatch / ValidityReport primitives
# ---------------------------------------------------------------------------

type WatchComparison = Literal["le", "lt", "ge", "gt", "between", "eq-zero"]


def _bound_float(value: object, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if math.isnan(result):
        raise ValueError(f"{name} must not be NaN.")
    return result


def _fingerprint_bound(value: float, /) -> float | str:
    if math.isinf(value):
        return "-inf" if value < 0.0 else "+inf"
    return 0.0 if value == 0.0 else value


def _validate_watch_bounds(
    comparison: WatchComparison, lower: float, upper: float, /
) -> None:
    match comparison:
        case "le" | "lt":
            if not math.isfinite(upper):
                raise ValueError(
                    f"Comparison {comparison!r} requires a finite upper bound."
                )
            if lower != -math.inf:
                raise ValueError(
                    f"Comparison {comparison!r} does not accept a lower bound; "
                    "use 'between' for two-sided bounds."
                )
        case "ge" | "gt":
            if not math.isfinite(lower):
                raise ValueError(
                    f"Comparison {comparison!r} requires a finite lower bound."
                )
            if upper != math.inf:
                raise ValueError(
                    f"Comparison {comparison!r} does not accept an upper bound; "
                    "use 'between' for two-sided bounds."
                )
        case "between":
            if not (math.isfinite(lower) and math.isfinite(upper)):
                raise ValueError(
                    "Comparison 'between' requires finite lower and upper bounds."
                )
            if lower > upper:
                raise ValueError("Comparison 'between' requires lower <= upper.")
        case "eq-zero":
            if not math.isfinite(upper) or upper < 0.0:
                raise ValueError(
                    "Comparison 'eq-zero' requires a finite nonnegative upper tolerance."
                )
            if lower != -math.inf:
                raise ValueError("Comparison 'eq-zero' does not accept a lower bound.")
        case _ as unreachable:
            assert_never(unreachable)


@final
class RegimeWatchSpec(StrictModule, NonTrainableState):
    """Static specification for one physical regime monitor."""

    __strict_contract__ = True

    watch_id: str = eqx.field(static=True)
    description: str = eqx.field(static=True)
    comparison: WatchComparison = eqx.field(static=True)
    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)
    unit: UnitDefinition | None = eqx.field(static=True)
    severity: DiagnosticSeverity = eqx.field(static=True)
    remediation: str = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        watch_id: str,
        description: str,
        comparison: WatchComparison,
        lower: float = -math.inf,
        upper: float = math.inf,
        unit: UnitDefinition | None = None,
        severity: DiagnosticSeverity = "warning",
        remediation: str = "",
    ) -> None:
        watch_id_ = canonical_identifier(watch_id, "watch_id")
        description_ = _nonempty_text(description, "description")
        comparison_ = parse(comparison, WatchComparison, "comparison")
        lower_ = _bound_float(lower, "lower")
        upper_ = _bound_float(upper, "upper")
        _validate_watch_bounds(comparison_, lower_, upper_)
        severity_ = parse(severity, DiagnosticSeverity, "severity")
        remediation_ = _optional_text_note(remediation, "remediation")
        self.watch_id = watch_id_
        self.description = description_
        self.comparison = comparison_
        self.lower = lower_
        self.upper = upper_
        self.unit = unit
        self.severity = severity_
        self.remediation = remediation_
        self.spec_id = canonical_fingerprint(
            {
                "kind": "regime-watch-spec",
                "watch_id": watch_id_,
                "description": description_,
                "comparison": comparison_,
                "lower": _fingerprint_bound(lower_),
                "upper": _fingerprint_bound(upper_),
                "unit": None if unit is None else unit.unit_id,
                "severity": severity_,
                "remediation": remediation_,
            }
        )


@final
class RegimeWatchEvaluation(StrictModule, NonTrainableState):
    """Device-traceable evaluation of one ``RegimeWatchSpec``."""

    spec: RegimeWatchSpec = eqx.field(static=True)
    observed_value: Array
    margin: Array
    within_regime: Array
    finite: Array

    @checked
    def __init__(
        self,
        spec: RegimeWatchSpec,
        observed_value: ArrayLike,
        margin: ArrayLike,
        within_regime: ArrayLike,
        finite: ArrayLike,
    ) -> None:
        observed_ = jnp.asarray(observed_value)
        if not jnp.issubdtype(observed_.dtype, jnp.inexact):
            observed_ = observed_.astype(jnp.float64)
        margin_ = jnp.asarray(margin)
        if not jnp.issubdtype(margin_.dtype, jnp.inexact):
            margin_ = margin_.astype(observed_.dtype)
        within_ = jnp.asarray(within_regime, dtype=jnp.bool_)
        finite_ = jnp.asarray(finite, dtype=jnp.bool_)
        if (
            margin_.shape != observed_.shape
            or within_.shape != observed_.shape
            or finite_.shape != observed_.shape
        ):
            raise ValueError("RegimeWatchEvaluation arrays must share a shape.")
        self.spec = spec
        self.observed_value = observed_
        self.margin = margin_
        self.within_regime = within_
        self.finite = finite_


@checked
def evaluate_regime_watch(
    spec: RegimeWatchSpec,
    observed: ArrayLike,
    /,
) -> RegimeWatchEvaluation:
    """Evaluate a physical regime monitor on device without host synchronization."""
    observed_ = jnp.asarray(observed)
    if not jnp.issubdtype(observed_.dtype, jnp.inexact):
        observed_ = observed_.astype(jnp.float64)
    if jnp.issubdtype(observed_.dtype, jnp.complexfloating):
        raise TypeError("RegimeWatch observed values must be real.")
    dtype = observed_.dtype
    finite_ = jnp.isfinite(observed_)
    lower = jnp.asarray(spec.lower, dtype=dtype)
    upper = jnp.asarray(spec.upper, dtype=dtype)
    match spec.comparison:
        case "le":
            raw_margin = upper - observed_
            within = finite_ & (observed_ <= upper)
        case "lt":
            raw_margin = upper - observed_
            within = finite_ & (observed_ < upper)
        case "ge":
            raw_margin = observed_ - lower
            within = finite_ & (observed_ >= lower)
        case "gt":
            raw_margin = observed_ - lower
            within = finite_ & (observed_ > lower)
        case "between":
            raw_margin = jnp.minimum(observed_ - lower, upper - observed_)
            within = finite_ & (observed_ >= lower) & (observed_ <= upper)
        case "eq-zero":
            abs_obs = jnp.abs(observed_)
            raw_margin = upper - abs_obs
            within = finite_ & (abs_obs <= upper)
        case _ as unreachable:
            assert_never(unreachable)
    max_val = jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    clamped_margin = jnp.where(
        jnp.isfinite(raw_margin),
        raw_margin,
        jnp.where(within, max_val, neg_inf),
    )
    margin = jnp.where(finite_, clamped_margin, neg_inf)
    return RegimeWatchEvaluation(spec, observed_, margin, within, finite_)


def _canonical_text_sequence(values: Sequence[str], name: str, /) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings.")
    return tuple(dict.fromkeys(_nonempty_text(item, name) for item in values))


def _ensure_concrete_tree(tree: object, context: str, /) -> None:
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(tree)):
        raise TypeError(
            f"{context} requires concrete host-readable values and cannot run "
            "inside JAX tracing."
        )


def _worst_watch_scalar(
    obs_np: np.ndarray,
    margin_np: np.ndarray,
    within_np: np.ndarray,
    finite_np: np.ndarray,
    /,
) -> float | None:
    if obs_np.size == 0:
        return None
    if obs_np.shape == ():
        return float(obs_np.item())
    flat_obs = obs_np.reshape(-1)
    flat_margin = margin_np.reshape(-1)
    flat_within = within_np.reshape(-1)
    flat_finite = finite_np.reshape(-1)
    nonfinite_indices = np.flatnonzero(~flat_finite)
    if nonfinite_indices.size > 0:
        return float(flat_obs[int(nonfinite_indices[0])])
    violated_indices = np.flatnonzero(~flat_within)
    worst_pos = int(np.argmin(flat_margin[violated_indices]))
    return float(flat_obs[int(violated_indices[worst_pos])])


def _watch_diagnostic_tolerance(spec: RegimeWatchSpec, /) -> Array | None:
    match spec.comparison:
        case "eq-zero":
            return jnp.asarray(spec.upper, dtype=jnp.float64)
        case "le" | "lt":
            return (
                jnp.asarray(spec.upper, dtype=jnp.float64) if spec.upper >= 0.0 else None
            )
        case "ge" | "gt":
            return (
                jnp.asarray(spec.lower, dtype=jnp.float64) if spec.lower >= 0.0 else None
            )
        case "between":
            return None
        case _ as unreachable:
            assert_never(unreachable)


def _watch_violation_diagnostic(
    model_id: str,
    watch: RegimeWatchEvaluation,
    phase: str,
    run_id: str | None,
    /,
) -> Diagnostic | None:
    within_np = np.asarray(watch.within_regime, dtype=np.bool_)
    if bool(np.all(within_np)):
        return None
    finite_np = np.asarray(watch.finite, dtype=np.bool_)
    obs_np = np.asarray(watch.observed_value, dtype=np.float64)
    margin_np = np.asarray(watch.margin, dtype=np.float64)
    worst_val = _worst_watch_scalar(obs_np, margin_np, within_np, finite_np)
    spec = watch.spec
    entities = (model_id, spec.watch_id) if spec.watch_id != model_id else (model_id,)
    message = (
        f"Regime watch {spec.watch_id!r} ({spec.description}) violated "
        f"comparison {spec.comparison!r} (lower={spec.lower}, upper={spec.upper}, "
        f"observed={worst_val})."
    )
    return Diagnostic(
        f"regime-watch.{spec.watch_id}",
        spec.severity,
        phase,
        message,
        entity_ids=entities,
        value=None if worst_val is None else jnp.asarray(worst_val, dtype=jnp.float64),
        tolerance=_watch_diagnostic_tolerance(spec),
        unit=None if spec.unit is None else spec.unit.symbol,
        remediation=spec.remediation or None,
        run_id=run_id,
    )


def _format_admissibility_reasons(bits: int, /) -> str:
    if bits == 0:
        return "margin-negative"
    names = [
        reason.name or str(int(reason))
        for reason in AdmissibilityReason
        if reason is not AdmissibilityReason.NONE and (bits & int(reason))
    ]
    domain_bits = bits >> DOMAIN_REASON_SHIFT
    if domain_bits:
        names.append(f"domain=0x{domain_bits:x}")
    return ",".join(names) if names else f"bits=0x{bits:x}"


def _admissibility_diagnostic(
    model_id: str,
    header: AdmissibilityHeader,
    phase: str,
    run_id: str | None,
    /,
) -> Diagnostic | None:
    eligible_np = np.asarray(header.eligible, dtype=np.bool_)
    if bool(np.all(eligible_np)):
        return None
    margin_np = np.asarray(header.margin, dtype=np.float64)
    reasons_np = np.asarray(header.reason_bits, dtype=np.uint32)
    worst_margin = float(np.min(margin_np)) if margin_np.size > 0 else 0.0
    combined_bits = (
        int(np.bitwise_or.reduce(reasons_np.reshape(-1))) if reasons_np.size > 0 else 0
    )
    reason_summary = _format_admissibility_reasons(combined_bits)
    entities = tuple(dict.fromkeys((model_id, header.model_id)))
    return Diagnostic(
        "admissibility.ineligible",
        "error",
        phase,
        f"Model {header.model_id!r} failed admissibility "
        f"(margin={worst_margin}, reasons={reason_summary}).",
        entity_ids=entities,
        value=jnp.asarray(worst_margin, dtype=jnp.float64),
        tolerance=jnp.asarray(0.0, dtype=jnp.float64),
        run_id=run_id,
    )


@final
class ValidityReport(StrictModule, NonTrainableState):
    """Device-traceable validity summary combining watches and admissibility."""

    watches: tuple[RegimeWatchEvaluation, ...]
    admissibility: AdmissibilityHeader
    model_id: str = eqx.field(static=True)
    declared_assumptions: tuple[str, ...] = eqx.field(static=True)
    neglected_terms: tuple[str, ...] = eqx.field(static=True)
    prepared_checks_passed: bool = eqx.field(static=True)
    report_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model_id: str,
        watches: Sequence[RegimeWatchEvaluation],
        admissibility: AdmissibilityHeader,
        declared_assumptions: Sequence[str] = (),
        neglected_terms: Sequence[str] = (),
        prepared_checks_passed: bool = True,
    ) -> None:
        model_id_ = canonical_identifier(model_id, "model_id")
        if isinstance(watches, (str, bytes)):
            raise TypeError("watches must be a sequence of RegimeWatchEvaluation values.")
        watches_ = tuple(watches)
        if any(not isinstance(watch, RegimeWatchEvaluation) for watch in watches_):
            raise TypeError("Every watch must be a RegimeWatchEvaluation.")
        assumptions_ = _canonical_text_sequence(
            declared_assumptions, "declared_assumptions"
        )
        neglected_ = _canonical_text_sequence(neglected_terms, "neglected_terms")
        if not isinstance(prepared_checks_passed, bool):
            raise TypeError("prepared_checks_passed must be a bool.")
        self.watches = watches_
        self.admissibility = admissibility
        self.model_id = model_id_
        self.declared_assumptions = assumptions_
        self.neglected_terms = neglected_
        self.prepared_checks_passed = prepared_checks_passed
        self.report_id = canonical_fingerprint(
            {
                "kind": "validity-report",
                "model_id": model_id_,
                "declared_assumptions": list(assumptions_),
                "neglected_terms": list(neglected_),
                "prepared_checks_passed": prepared_checks_passed,
                "watch_specs": [watch.spec.spec_id for watch in watches_],
                "admissibility_evidence_id": admissibility.evidence_id,
            }
        )

    @property
    def all_within_regime(self) -> Array:
        """Return scalar conjunction of prepared checks, watches, and admissibility."""
        status = jnp.asarray(self.prepared_checks_passed, dtype=jnp.bool_)
        status = status & self.admissibility.globally_eligible
        for watch in self.watches:
            status = status & jnp.all(watch.within_regime)
        return status

    @property
    def finite(self) -> Array:
        """Return scalar conjunction of finiteness over all watches and admissibility."""
        nonfinite_bit = jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32)
        status = jnp.all(jnp.isfinite(self.admissibility.margin)) & jnp.all(
            (self.admissibility.reason_bits & nonfinite_bit) == 0
        )
        for watch in self.watches:
            status = status & jnp.all(watch.finite)
        return status

    def to_diagnostics(
        self,
        /,
        *,
        phase: str = "runtime",
        run_id: str | None = None,
    ) -> tuple[Diagnostic, ...]:
        """Bridge violated watches and ineligible admissibility to host Diagnostics."""
        _ensure_concrete_tree(self, "ValidityReport.to_diagnostics")
        diagnostics: list[Diagnostic] = []
        if not self.prepared_checks_passed:
            diagnostics.append(
                Diagnostic(
                    "validity.prepared-checks-failed",
                    "error",
                    phase,
                    f"Prepared validity checks failed for model {self.model_id!r}.",
                    entity_ids=(self.model_id,),
                    run_id=run_id,
                )
            )
        for watch in self.watches:
            record = _watch_violation_diagnostic(self.model_id, watch, phase, run_id)
            if record is not None:
                diagnostics.append(record)
        admissibility_record = _admissibility_diagnostic(
            self.model_id, self.admissibility, phase, run_id
        )
        if admissibility_record is not None:
            diagnostics.append(admissibility_record)
        return tuple(diagnostics)


def _reduce_header_to_scalar(header: AdmissibilityHeader, /) -> AdmissibilityHeader:
    if header.margin.shape == ():
        return header
    if header.margin.size == 0:
        margin = jnp.asarray(
            jnp.finfo(header.margin.dtype).max, dtype=header.margin.dtype
        )
        reasons = jnp.asarray(0, dtype=jnp.uint32)
    else:
        margin = jnp.min(header.margin)
        reasons = jnp.bitwise_or.reduce(header.reason_bits.reshape(-1))
    return AdmissibilityHeader(margin, reasons, header.model_id, header.evidence_id)


def _validate_validity_reports(
    reports: Sequence[ValidityReport], /
) -> tuple[ValidityReport, ...]:
    if isinstance(reports, (str, bytes)):
        raise TypeError("reports must be a sequence of ValidityReport values.")
    items = tuple(reports)
    if not items:
        raise ValueError("At least one validity report is required.")
    if any(not isinstance(item, ValidityReport) for item in items):
        raise TypeError("Every report must be a ValidityReport.")
    return items


def _combine_report_admissibility(
    items: tuple[ValidityReport, ...], model_id: str, /
) -> AdmissibilityHeader:
    headers = tuple(item.admissibility for item in items)
    first_shape = headers[0].margin.shape
    if any(header.margin.shape != first_shape for header in headers[1:]):
        headers = tuple(_reduce_header_to_scalar(header) for header in headers)
    return combine_admissibility(headers, model_id)


def combine_validity_reports(
    reports: Sequence[ValidityReport],
    model_id: str,
    /,
) -> ValidityReport:
    """Combine subsystem validity reports without dropping watches or failure bits."""
    items = _validate_validity_reports(reports)
    model_id_ = canonical_identifier(model_id, "model_id")
    combined_admissibility = _combine_report_admissibility(items, model_id_)
    watches = tuple(watch for item in items for watch in item.watches)
    assumptions = tuple(
        dict.fromkeys(
            assumption for item in items for assumption in item.declared_assumptions
        )
    )
    neglected = tuple(
        dict.fromkeys(term for item in items for term in item.neglected_terms)
    )
    prepared_ok = all(item.prepared_checks_passed for item in items)
    return ValidityReport(
        model_id_,
        watches,
        combined_admissibility,
        declared_assumptions=assumptions,
        neglected_terms=neglected,
        prepared_checks_passed=prepared_ok,
    )


__all__ = [
    "DOMAIN_REASON_SHIFT",
    "AdmissibilityHeader",
    "AdmissibilityReason",
    "AdmissibilityTransitionRequest",
    "DerivativeFailureMode",
    "RegimeWatchEvaluation",
    "RegimeWatchSpec",
    "SwitchDeclaration",
    "SwitchSiteRecord",
    "SwitchSmoothness",
    "ValidityReport",
    "WatchComparison",
    "collect_switches",
    "combine_admissibility",
    "combine_validity_reports",
    "domain_guard",
    "evaluate_regime_watch",
    "first_order_only",
    "force_switch_branch",
    "guard_derivative_validity",
    "poison_domain_guards",
    "reason_bits_where",
    "refuse_derivative_dependencies",
    "safe_norm",
    "static_select",
    "switch_abs",
    "switch_clip",
    "switch_maximum",
    "switch_minimum",
    "switch_where",
    "without_slope",
]
